############
### HEAD ###
############
### STANDARD
from pathlib import Path
import argparse as ap
import os
from typing import Any
from datetime import datetime
import more_itertools as mi
import contextlib as ctx

### EXTERNAL
import pydantic as pyd
import torch
import torch.multiprocessing as mp
import psutil

### INTERNAL
from my import ut, typist
from .cloud_setup import SECRETS, VOLUMES, IMAGE, APP, SPACE_PATH
from .CloudWorker import CloudWorker


############
### DATA ###
############
READ_DIR = Path(__file__).parent
yaml_data = typist.from_file(READ_DIR / 'parameters.yaml')
PARAMS = yaml_data['generic_params']
MODEL_PARAMS = yaml_data['model_params']
LOCAL_DATA_DIR = Path('/Volume/USB-1TB/')


############
### BODY ###
############
def list_files(filetype: str, start: str, end: str) -> list[pyd.FilePath]:
    """List documents to be processed from the mounted Space.

    Args:
        filetype: The directory of files to process in the mounted Space
        start: The first uid to be processed
        end: The last uid to be processed

    Returns:
        Dictionary mapping document names to their byte contents.
    """
    root = SPACE_PATH / filetype
    assert root.exists(), f'Bucket path {root} does not exist.'
    assert root.is_dir(), f'Bucket path {root} is not a directory.'

    assert start and end, 'Start and end UIDs must be provided.'
    assert start <= end, 'Start UID must be less than or equal to end UID.'

    # Filter files by start and end
    return list(
        filter(
            lambda file: file.is_file() and start <= file.stem <= end,
            root.glob('*'),
        )
    )


def finalize_params(params: dict) -> dict:
    """Finalize inference parameters based on user input."""
    if llm := params.get('llm', ''):
        params['use_llm'] = True
        if llm == 'openai':
            pass
        elif llm == 'claude':
            if not params.get('claude_api_key', ''):
                params['claude_api_key'] = os.environ['ANTHROPIC_API_KEY']
            assert ut.has_all(params, 'claude_api_key', 'claude_model_name')
        elif llm == 'gemini':
            if not params.get('gemini_api_key', ''):
                params['gemini_api_key'] = os.environ['GEMINI_API_KEY']
            assert ut.has_all(params, 'gemini_api_key', 'gemini_model_name')
        elif llm == 'vertex':
            assert ut.has_all(params, 'vertex_api_key', 'vertex_project_id', 'vertex_model_name')
        elif llm == 'azure':
            assert ut.has_all(params, 'azure_api_key', 'azure_endpoint', 'deployment_name')
        elif llm == 'ollama':
            assert ut.has_all(params, 'ollama_api_url', 'ollama_model')
        else:
            raise ValueError(f'Unsupported LLM specified: {llm}')

    return params


@APP.function(
    gpu='T4:4',
    retries=3,
    volumes=VOLUMES,  # type: ignore
    image=IMAGE,
    timeout=3600,
    secrets=list(SECRETS.values()),
    include_source=True,
)
def modal_read(filetype: str, start: str, end: str, params: dict[str, Any]) -> dict[str, dict]:
    """Process multiple PDF documents in parallel across 4 GPUs.

    This function uses multiprocessing to distribute documents across 4 T4 GPUs.
    Each GPU gets its own worker process pool, processing documents in parallel.

    Args:
        filetype: The directory of files to process in the mounted Space
        start: The first uid to be processed
        end: The last uid to be processed
        params: Arguments passed to Marker's ConfigParser (e.g., use_llm=True)

    Returns:
        Dictionary mapping document names to their processing results:
        {
            doc_name: {
                'text': str,              # Extracted markdown text
                'images': list,           # Extracted images
                'metadata': dict,         # Document metadata
            }
        }
    """
    t0 = datetime.now()

    docs = list_files(filetype, start, end)

    # I. Identify the files that we've been asked to parse
    if not (n_docs := len(docs)):
        return {}

    # II. Split workload across available devices
    if has_cuda := torch.cuda.is_available():
        with ctx.suppress(RuntimeError):
            mp.set_start_method('spawn', force=True)

    n_cpus = psutil.cpu_count(logical=False) or 1
    n_gpus = torch.cuda.device_count() or 1 if has_cuda else 1
    # n_tasks = 4
    # n_proc = n_gpus * n_tasks
    # n_threads = max(2, n_cpus // (n_gpus * n_tasks))

    if n_cpus < n_gpus * 2:
        n_tasks = 1
        n_gpus = 1
        n_threads = n_cpus
        n_proc = 1
    else:
        n_tasks = max(1, n_cpus // (n_gpus * 2))
        n_proc = n_gpus * n_tasks
        n_threads = max(2, n_cpus // n_proc)

    print(f'Processing {n_docs} documents ({n_gpus=}, {n_tasks=})')
    print(f'Total processes: {n_proc}, torch threads per process: {n_threads}')

    # Distribute tasks across GPUs
    # We'll create n_gpus pools, one per GPU
    results = {}

    # Process each GPU's chunk in parallel
    # We create one pool per GPU, with n_tasks processes
    pools = []
    async_results = []

    params = finalize_params(params)

    try:
        # Create a pool for each GPU
        for _gpu, _files in enumerate(map(list, mi.distribute(n_gpus, docs))):
            print(f'Spinning up GPU {_gpu} to process {len(_files)} documents')

            # Create pool with worker_init that sets GPU
            pool = mp.Pool(
                processes=n_tasks,
                initializer=CloudWorker.connect,
                initargs=(params.copy(), _gpu, n_tasks, n_threads),
                maxtasksperchild=10,  # Recycle workers to prevent memory leaks
            )
            pools.append(pool)

            # Submit tasks asynchronously
            async_results.extend(pool.apply_async(CloudWorker.work, [file]) for file in _files)

        # Collect results
        for async_result in async_results:
            doc_name, result = async_result.get(timeout=120)
            if result is not None:
                results[doc_name] = result
                print(f'Completed: {doc_name} ({result.get("page_count", 0)} pages)')
            else:
                print(f'Failed: {doc_name}')
                results[doc_name] = {'error': 'Processing failed'}

    finally:
        # Clean up all pools
        for pool in pools:
            pool.close()
            pool.join()

    # Report statistics
    elapsed = datetime.now() - t0
    print(f'🟩 Done in {elapsed}')

    return results


def build_uid_range(filetype: str, num: int, offset: float = 0.0) -> tuple[str, str]:
    """Build start and end UIDs based on num and offset.

    Args:
        filetype: The directory of files to process in the mounted Space
        num: Number of documents to process
        offset: Percentage (0.0-1.0) or absolute offset to start from

    Returns:
        Tuple of (start_uid, end_uid)
    """
    assert num > 0, 'Number of documents to process must be positive.'

    source_dir = LOCAL_DATA_DIR / filetype
    dest_dir = LOCAL_DATA_DIR / 'md'
    ut.validate_dir(source_dir, dest_dir)

    existing = {f.stem for f in dest_dir.glob('*.md')}
    remaining = list(sorted({f.stem for f in source_dir.glob(f'*.{filetype}')} - existing))
    n_remaining = len(remaining)

    if isinstance(offset, float) and 0.0 <= offset < 1.0:
        abs_offset = int(n_remaining * offset)
    elif isinstance(offset, (int, float)) and offset >= 1.0:
        abs_offset = int(offset)
    else:
        abs_offset = 0

    start_idx = min(abs_offset, n_remaining - 1)
    end_idx = start_idx + num - 1  # inclusive

    return (
        remaining[start_idx],
        remaining[min(end_idx - 1, n_remaining - 1)],
    )


############
### MAIN ###
############
def local_read(*files: pyd.FilePath):
    """Local read entrypoint."""
    raise NotImplementedError('Local transformation is not yet implemented.')


@APP.local_entrypoint()
def remote_read(source: str, num: int = 64, offset: float = 0.0, llm: str = ''):
    """Remote read entrypoint."""
    params = PARAMS.copy()
    if llm:
        assert llm in MODEL_PARAMS, f'LLM {llm} not supported.'
        params |= MODEL_PARAMS[llm]
        params['use_llm'] = True

    start, end = build_uid_range(source, num, offset)

    modal_read.remote(source, start, end, params)


def parse_args() -> ap.Namespace:
    """Parse command-line arguments."""
    parser = ap.ArgumentParser(description='Read image & PDF files into markdown documents.')

    parser.add_argument(
        'env',
        choices=['remote', 'local'],
        default='remote',
        help='Whether to run inference locally (requires GPU) or via the Modal serverless cloud.',
    )
    parser.add_argument(
        'source',
        choices=['jpg', 'tif', 'pdf', 'png'],
        help='The Space directory to parse files from, or a path to a local directory.',
    )
    parser.add_argument(
        '-n',
        '--num',
        type=int,
        default=64,
        help='The number of documents to process. Set to -1 to process all documents.',
    )
    parser.add_argument(
        '--offset',
        type=float,
        default=0.0,
        help='Optional percentage (e.g. 0.5) or absolute (e.g. 125) offset to start from.',
    )
    parser.add_argument(
        '--llm',
        choices=['', *MODEL_PARAMS.keys()],
        default='',
        help='What LLM to use for validation & correction, if any.',
    )
    return parser.parse_args()


def main():
    """Main function."""
    # I. Parse, clean, & validate args
    args = parse_args()

    if args.env == 'local':
        raise NotImplementedError('Local transformation is not yet implemented.')
    else:
        remote_read(args.source, args.num, args.offset, args.llm)


if __name__ == '__main__':
    main()

# --------------------
# VII. Deployment Guide
# --------------------
"""
Deploy this app to Modal:

```shell
modal deploy infra/py/modal/deploy.py
```

Once deployed, invoke from another Python process:

```python
import modal

# Get the function
parse_fn = modal.Function.from_name("my-ocr", "parse_documents")

# Prepare documents
with open('document1.pdf', 'rb') as f1, open('document2.pdf', 'rb') as f2:
    documents = {
        'doc1.pdf': f1.read(),
        'doc2.pdf': f2.read(),
    }

# Process documents across 4 GPUs in parallel
results = parse_fn.remote(documents, use_llm=False)

# Access results
for doc_name, result in results.items():
    if 'error' not in result:
        print(f"{doc_name}: {result['page_count']} pages")
        print(result['text'][:200])  # First 200 chars
```

## Architecture

This implementation uses **multiprocessing** for parallel GPU utilization:

1. **4 GPU pools**: One `multiprocessing.Pool` per T4 GPU
2. **2 workers per GPU**: Each pool has 2 worker processes (8 total processes)
3. **Document distribution**: Documents are split into 4 chunks, one per GPU
4. **Isolation**: Each worker sets `CUDA_VISIBLE_DEVICES` to see only its GPU
5. **Efficient model loading**: Models loaded once per worker via `worker_init`

### Why Multiprocessing?

- **Threading**: Blocked by Python's GIL, can't parallelize CPU-bound work
- **Asyncio**: Only for I/O concurrency, doesn't help with GPU compute
- **Multiprocessing**: ✅ True parallelism, separate process per GPU, no GIL

### Performance Tuning

Adjust these constants in `parse_documents()`:
- `N_DEVICES = 4`: Number of GPUs (match your Modal GPU count)
- `WORKERS_PER_GPU = 2`: Processes per GPU (tune based on GPU memory)
- `maxtasksperchild=10`: Recycle workers after N tasks (prevents memory leaks)

Modal will auto-scale instances and scale back to 0 when idle.
"""
