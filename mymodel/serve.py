############
### HEAD ###
############
### STANDARD
from typing import Any, ClassVar
from enum import Enum
from pathlib import Path
import argparse
import asyncio as aio
import logging
import shutil
import signal

### EXTERNAL
import aiohttp
import pydantic as pyd
from quart import Quart
from hypercorn.config import Config
from hypercorn.asyncio import serve

### INTERNAL
from my import ut, env
from .common import MY_LOCAL, NUCLEUS_HOST, NUCLEUS_MODE, NUCLEUS_PORT
from .catalogue import Registry, ModelCard, OPTIMIZERS, DEFAULT_MODEL_DIR
from .web import AuthMiddleware, SSLConfig  # SSLConfig used for optional TLS on the mgmt API

# The runner. Modern vLLM serves the OpenAI API natively (`vllm serve`), so Semioserve no longer
# reimplements embed/complete/chat — it is a *catalogue-driven launcher*: it resolves a model from
# the catalogue, builds the `vllm serve` command from the card's `build_args`, supervises the
# subprocess, and exposes a thin, auth-protected management API. A gateway (LiteLLM) fronts it.

logger = logging.getLogger('mymodel.serve')


############
### DATA ###
############
class OpsStance(Enum):
    """Deployment posture — development relaxes TLS client-auth and enables interactive prompts."""

    DEV = 'dev'
    PRD = 'prd'

    def is_dev(self) -> bool:
        """Whether this is the development posture."""
        return self is OpsStance.DEV


def _to_flags(build_args: dict[str, Any]) -> list[str]:
    """Render a card's ``build_args`` dict as ``vllm serve`` CLI flags (bools become bare flags)."""
    flags: list[str] = []
    for key, value in build_args.items():
        flag = f'--{key.replace("_", "-")}'
        if value is True:
            flags.append(flag)
        elif value is False or value is None:
            continue
        else:
            flags.extend([flag, str(value)])
    return flags


class VLLMServer(pyd.BaseModel, arbitrary_types_allowed=True):
    """One vLLM-native OpenAI server subprocess, serving a single catalogued model."""

    card: ModelCard
    host: str
    port: int
    model_dir: Path
    api_key: str = ''
    process: aio.subprocess.Process | None = None

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible base URL this server listens on."""
        return f'http://{self.host}:{self.port}/v1'

    @property
    def model_ref(self) -> str:
        """Local weights path if present, else the HuggingFace id for vLLM to fetch."""
        local = (self.model_dir / self.card.path).expanduser()
        return str(local) if local.exists() else self.card.hfname

    def argv(self, build_args: dict[str, Any]) -> list[str]:
        """Build the full ``vllm serve`` argument vector for this model."""
        argv = [
            'vllm',
            'serve',
            self.model_ref,
            '--served-model-name',
            self.card.myname,
            '--host',
            self.host,
            '--port',
            str(self.port),
        ]
        if self.api_key:
            argv += ['--api-key', self.api_key]
        return argv + _to_flags(build_args)

    async def start(self, build_args: dict[str, Any]) -> None:
        """Launch the vLLM server subprocess (does not block on readiness)."""
        argv = self.argv(build_args)
        if not shutil.which(argv[0]):
            raise RuntimeError('`vllm` is not on PATH; install the serving extra to launch models.')
        logger.info('Launching %s on :%d -> %s', self.card.myname, self.port, self.model_ref)
        self.process = await aio.create_subprocess_exec(*argv)

    async def healthy(self, session: aiohttp.ClientSession) -> bool:
        """Whether the vLLM server answers its ``/health`` endpoint."""
        try:
            async with session.get(f'http://{self.host}:{self.port}/health') as resp:
                return resp.status == 200
        except aiohttp.ClientError:
            return False

    async def stop(self) -> None:
        """Terminate the vLLM server subprocess if it is running."""
        if self.process and self.process.returncode is None:
            self.process.terminate()
            await self.process.wait()


############
### BODY ###
############
class Semioserve:
    """Catalogue-driven supervisor for one or more vLLM-native OpenAI servers."""

    INST: ClassVar['Semioserve | None'] = None

    root: Path
    mode: OpsStance
    registry: Registry
    servers: dict[str, VLLMServer]

    shutdown_flag: aio.Event
    sesh: aiohttp.ClientSession
    serving_config: Config

    # -------------------
    # `0` Initial Methods
    # -------------------
    def __new__(cls, *args, **kwargs) -> 'Semioserve':
        """Enforce a single management-server instance (the Quart routes read it as a singleton)."""
        if not cls.INST:
            cls.INST = super().__new__(cls)
        return cls.INST

    def __init__(
        self,
        models: list[str],
        host: str = NUCLEUS_HOST,
        port: int = NUCLEUS_PORT,
        dev_mode: bool = True,
        directory: Path = MY_LOCAL,
        catalogue: Path = OPTIMIZERS,
    ):
        """Resolve the requested models from the catalogue and prepare the management server."""
        self.mode = OpsStance.DEV if dev_mode else OpsStance.PRD
        self.host = host
        self.port = port
        self.shutdown_flag = aio.Event()

        # I. Validate the local environment
        self.root = Path(directory).expanduser().resolve()
        for dirname in ('models', 'logs', 'metrics', 'data'):
            ut.validate_dir(self.root / dirname)

        # II. Load the catalogue and resolve each requested `VERB:name` (or bare name) spec
        self.registry = Registry(catalogue)
        self.servers = {}
        for i, spec in enumerate(models):
            myname = spec.split(':', 1)[-1]
            if myname not in self.registry.models:
                raise KeyError(f'Model {myname!r} is not in the catalogue {catalogue.name}.')
            self.servers[myname] = VLLMServer(
                card=self.registry.models[myname],
                host=host,
                port=port + 1 + i,  # each model gets its own port; the app keeps `port`
                model_dir=self.root / 'models'
                if (self.root / 'models').exists()
                else DEFAULT_MODEL_DIR,
                api_key=env.get('LOCAL_VLLM_API_KEY', ''),
            )

        # III. Configure the management HTTP server (auth in production only)
        # Serve the management API over TLS when a cert pair is present under <root>/ssl,
        # otherwise fall back to plain HTTP (typical in development).
        ssl_dir = self.root / 'ssl'
        cert, key, ca = ssl_dir / 'server.crt', ssl_dir / 'server.key', ssl_dir / 'ca.crt'
        if cert.exists() and key.exists():
            self.serving_config = SSLConfig(
                cert_path=cert,
                key_path=key,
                ca_path=ca if self.mode.is_dev() and ca.exists() else None,
            ).hypercorn_config
        else:
            self.serving_config = Config()
        self.serving_config.bind = [f'{host}:{port}']

    # ------------------
    # `x` Public Methods
    # ------------------
    async def launch(self) -> None:
        """Start every resolved model's vLLM server subprocess."""
        for server in self.servers.values():
            build_args, _ = self.registry.resolve_args(server.card)
            await server.start(build_args)

    async def status(self) -> dict[str, Any]:
        """Report the active servers (with live health) and the full catalogue."""
        active = {
            myname: {
                'verb': server.card.verb.write(),
                'url': server.base_url,
                'healthy': await server.healthy(self.sesh),
            }
            for myname, server in self.servers.items()
        }
        return {'active': active, 'catalogue': sorted(self.registry.models)}

    async def shutdown(self) -> None:
        """Stop all vLLM subprocesses and signal the management server to exit."""
        for server in self.servers.values():
            await server.stop()
        self.shutdown_flag.set()

    def build_app(self) -> Quart:
        """Assemble the management Quart app (auth-wrapped outside development)."""
        app = Quart('semioserve')

        @app.route('/models', methods=['GET'])
        async def _models():
            return await self.status()

        @app.route('/health', methods=['GET'])
        async def _health():
            return {'status': 'ok', 'models': len(self.servers)}

        if not self.mode.is_dev():
            app.asgi_app = AuthMiddleware(app.asgi_app)  # type: ignore[assignment]
        return app

    async def run(self) -> None:
        """Launch the model servers and serve the management API until shutdown."""
        self.sesh = aiohttp.ClientSession()
        aio.get_event_loop().add_signal_handler(signal.SIGTERM, lambda: self.shutdown_flag.set())
        logger.info(
            'Serving %d model(s) via catalogue %s', len(self.servers), self.registry.index_file.name
        )
        try:
            await self.launch()
            await serve(
                self.build_app(), self.serving_config, shutdown_trigger=self.shutdown_flag.wait
            )
        finally:
            await self.shutdown()
            await self.sesh.close()


############
### MAIN ###
############
def main() -> None:
    """Parse arguments and run the catalogue-driven vLLM launcher."""
    parser = argparse.ArgumentParser('Launch vLLM OpenAI servers for catalogued models.')
    parser.add_argument(
        'models',
        nargs='+',
        help='Catalogue model names (or `VERB:name`) to serve, one vLLM server each.',
    )
    parser.add_argument('--host', default=NUCLEUS_HOST, help='Management server host.')
    parser.add_argument('--port', type=int, default=NUCLEUS_PORT, help='Management server port.')
    parser.add_argument(
        '--dev_mode',
        action='store_true',
        default=NUCLEUS_MODE.lower().startswith('dev'),
        help='Development mode (disables JWT auth on the management API).',
    )
    parser.add_argument('--directory', type=Path, default=MY_LOCAL, help='Local root directory.')
    parser.add_argument('--catalogue', type=Path, default=OPTIMIZERS, help='Catalogue YAML file.')

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    aio.run(Semioserve(**vars(args)).run())


if __name__ == '__main__':
    main()
