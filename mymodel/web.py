############
### HEAD ###
############
### STANDARD
from typing import ClassVar
from collections.abc import Callable
import ssl
import time
import logging
import functools as ft
from urllib.parse import parse_qs

### EXTERNAL
import pydantic as pyd
import jwt
from hypercorn.config import Config

### INTERNAL
from my import ut, env, RegexStore

# Vendored out of the ai monorepo (`_0_types/_1_structs/web/SSLConfig.py` and
# `_2_generics/AuthMiddleware.py`) so the serving layer depends only on my-basis, not ai. The
# only substantive change is dropping the `logfire` observability dep for stdlib `logging`.

logger = logging.getLogger('mymodel.web')


############
### BODY ###
############
class SSLConfig(pyd.BaseModel):
    """SSL configuration for both client and server."""

    cert_path: pyd.FilePath
    key_path: pyd.FilePath
    ca_path: pyd.FilePath | None = None

    @pyd.model_validator(mode='after')
    def _validate_ssl_config(self) -> 'SSLConfig':
        ut.validate_file(self.cert_path)
        ut.validate_file(self.key_path)
        return self

    @ft.cached_property
    def server_context(self) -> ssl.SSLContext:
        """Create the SSL context for the server."""
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.load_cert_chain(self.cert_path, self.key_path)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        return context

    @ft.cached_property
    def client_context(self) -> ssl.SSLContext:
        """Create the SSL context for the client."""
        context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
        if self.ca_path and self.ca_path.exists():
            context.load_verify_locations(cafile=str(self.ca_path))
        context.load_cert_chain(self.cert_path, self.key_path)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        return context

    @ft.cached_property
    def hypercorn_config(self) -> Config:
        """Create a Hypercorn config carrying these SSL settings."""
        config = Config()
        config.certfile = str(self.cert_path)
        config.keyfile = str(self.key_path)
        if self.ca_path:
            config.ca_certs = str(self.ca_path)
        return config


class AuthMiddleware:
    """ASGI middleware verifying a Keycloak-issued JWT on every HTTP/websocket connection."""

    RGXS: ClassVar[RegexStore] = RegexStore.new(
        bearer=r'Bearer (?P<token>\S+)',
    )

    app: Callable
    algorithm: str = 'HS512'

    def __init__(self, app: Callable, algorithm: str = 'HS512'):
        """Wrap an ASGI ``app``, verifying tokens with the given HMAC ``algorithm``."""
        self.app = app
        self.algorithm = algorithm

    async def __call__(self, scope, receive, send):
        """Authenticate the connection, then delegate to the wrapped app (or reject with 401)."""
        _type = scope.get('type', '')
        client_tuple = scope.get('client', ['UNKNOWN', 0000])
        client = f'{client_tuple[0]}:{client_tuple[1]}'

        if _type == 'websocket':
            # I. For websocket connections, extract token from URL query string
            query_string = parse_qs(scope.get('query_string', b'').decode())
            token = query_string.get('auth', [None])[0]
            if err := self.verify_token(token, client):
                logger.error('Websocket authentication error: %s', err)
                return await self.wss_error(receive, send)
        else:
            # II. For HTTP connections, extract token from authorization header
            auth_header = next(
                (value for key, value in scope.headers.items() if key.lower() == b'authorization'),
                b'',
            ).decode()
            match = self.RGXS.fullmatch('bearer', auth_header)
            if err := self.verify_token(match.at('token'), client):
                logger.error('HTTPS authentication error: %s', err)
                return await self.https_error(receive, send)

        logger.info('Authenticated %s', client)
        return await self.app(scope, receive, send)

    def verify_token(self, token: str | None, client: str = '') -> str:
        """Verify that ``token`` is a valid, unexpired JWT issued by Keycloak for this service."""
        if not token:
            return f'No token received from {client}'
        try:
            payload = jwt.decode(token, env.KEYCLOAK_SECRET, algorithms=[self.algorithm])
        except jwt.PyJWTError:
            return f'Invalidly-encoded JWT token received from {client}'

        # Perform additional checks here, e.g., expiration, issuer, etc.
        if payload['iss'] != env.KEYCLOAK_ISSUER:
            return f'Invalid issuer from {client}: {payload["iss"]}'
        if payload['exp'] < time.time():
            return f'Expired JWT token from {client}: {payload["exp"]}'
        if payload['aud'] != 'nexus':
            return f'Invalid audience from {client}: {payload["aud"]}'

        return ''

    async def wss_error(self, receive, send):
        """Close a websocket connection that failed authentication."""
        await send(dict(type='websocket.close', code=4000, reason='Authentication failed'))

    async def https_error(self, receive, send):
        """Respond 401 Unauthorized to an HTTP connection that failed authentication."""
        await send(
            dict(
                type='http.response.start',
                status=401,
                headers=[(b'content-type', b'text/plain')],
            )
        )
        await send(dict(type='http.response.body', body=b'Unauthorized', more_body=False))
