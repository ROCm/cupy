"""
This file must not depend on any other CuPy modules.
"""
from __future__ import annotations

import ctypes
import functools
import glob
import importlib.metadata
import json
import os
import os.path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from typing import Any
import warnings


# '' for uninitialized, None for non-existing
_cuda_path = ''
_nvcc_path = ''
_rocm_path = ''
_hipcc_path = ''
_cub_path = ''

"""
Library Preloading
------------------

Wheel packages are built against specific versions of CUDA libraries
(cuTENSOR/NCCL).
To avoid loading wrong version, these shared libraries are manually
preloaded.

Example of `_preload_config` is as follows:

{
    # installation source
    'packaging': 'pip',

    # CUDA version string
    'cuda': '11.0',

    'nccl': {
        # NCCL version string
        'version': '2.8.0',

        # names of the shared library
        'filenames': ['libnccl.so.X.Y.Z']
    }
}

The configuration file is intended solely for internal purposes and
not expected to be parsed by end-users.
"""

_preload_config = None

_preload_libs = {
    'nccl': None,
    'cutensor': None,
}

_debug = os.environ.get('CUPY_DEBUG_LIBRARY_LOAD', '0') == '1'


def _log(msg: str) -> None:
    if _debug:
        sys.stderr.write(f'[CUPY_DEBUG_LIBRARY_LOAD] {msg}\n')
        sys.stderr.flush()


def get_cuda_path():
    # Returns the CUDA installation path or None if not found.
    global _cuda_path
    if _cuda_path == '':
        _cuda_path = _get_cuda_path()
    return _cuda_path


def get_nvcc_path():
    # Returns the path to the nvcc command or None if not found.
    global _nvcc_path
    if _nvcc_path == '':
        _nvcc_path = _get_nvcc_path()
    return _nvcc_path


def get_rocm_path():
    # Returns the ROCm installation path or None if not found.
    global _rocm_path
    if _rocm_path == '':
        _rocm_path = _get_rocm_path()
    return _rocm_path


def get_hipcc_path():
    # Returns the path to the hipcc command or None if not found.
    global _hipcc_path
    if _hipcc_path == '':
        _hipcc_path = _get_hipcc_path()
    return _hipcc_path


def get_cub_path():
    # Returns the CUB header path or None if not found.
    global _cub_path
    if _cub_path == '':
        _cub_path = _get_cub_path()
    return _cub_path


_PLATFORM_LINUX = sys.platform.startswith('linux')
_PLATFORM_WIN32 = sys.platform.startswith('win32')


def _get_conda_cuda_path():
    """This works since CUDA 12.0+."""
    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix is None:
        return None
    if _PLATFORM_LINUX:
        plat = platform.machine()
        if plat == 'aarch64':
            if os.path.exists('/etc/nv_tegra_release'):
                arch = f'{plat}-linux'
            else:
                arch = 'sbsa-linux'
        else:
            arch = f'{plat}-linux'
        cuda_path = os.path.join(conda_prefix, 'targets', arch)
    elif _PLATFORM_WIN32:
        cuda_path = os.path.join(conda_prefix, 'Library')
    else:
        assert False

    return cuda_path if os.path.exists(cuda_path) else None


def _get_cuda_path():
    # Derive the CUDA root from NVRTC's location via pathfinder.
    # Pathfinder's search order (site-packages -> conda -> system ->
    # CUDA_PATH) ensures consistent priority.

    # Use conda CUDA path. This ensures that only when CuPy is installed via
    # conda will we pick up the conda CUDA path. If CuPy is installed to a
    # conda env but via pip, we proceed to the next detection method so as to
    # help avoid mix-n-match (between pip/conda).
    config = get_preload_config()
    if config is not None and config['packaging'] == 'conda':
        conda_cuda_path = _get_conda_cuda_path()
        if conda_cuda_path is not None:
            return conda_cuda_path

    from cuda.pathfinder import (
        load_nvidia_dynamic_lib, DynamicLibNotFoundError)
    try:
        nvrtc = load_nvidia_dynamic_lib('nvrtc')
    except DynamicLibNotFoundError:
        pass
    else:
        # realpath normalizes ".." components and resolves symlinks
        # (e.g. conda's lib-dynload/../../libnvrtc.so).
        cuda_path = os.path.dirname(
            os.path.dirname(os.path.realpath(nvrtc.abs_path)))
        if nvrtc.found_via == 'conda':
            conda_cuda_path = _get_conda_cuda_path()
            assert conda_cuda_path.startswith(cuda_path)
            return conda_cuda_path
        elif nvrtc.found_via == 'site-packages':
            # CUDA 13+: unified layout nvidia/cu<major>/{bin,include,lib}
            # CUDA 12.x: splayed layout nvidia/cuda_nvrtc/ — no single root
            if re.search(r'site-packages.*nvidia.*cu\d{2}', cuda_path):
                if _PLATFORM_WIN32:
                    cuda_path = os.path.dirname(cuda_path)
                return cuda_path
            return None
        # System CTK or CUDA_PATH/CUDA_HOME.
        # On Windows CUDA 13+, DLLs are in bin\x64\ instead of bin\,
        # so dirname x2 gives ...\bin rather than the CUDA root.
        if _PLATFORM_WIN32 and os.path.basename(cuda_path) == 'bin':
            cuda_path = os.path.dirname(cuda_path)
        return cuda_path

    # Use typical path (not covered by pathfinder)
    if os.path.exists('/usr/local/cuda'):
        return '/usr/local/cuda'

    return None


def _get_nvcc_path():
    # Honor the "NVCC" env var (e.g., "ccache nvcc")
    nvcc_path = os.environ.get('NVCC', None)
    if nvcc_path is not None:
        return nvcc_path

    # Use pathfinder (searches site-packages, conda, system, CUDA_PATH)
    from cuda.pathfinder import find_nvidia_binary_utility
    nvcc_path = find_nvidia_binary_utility('nvcc')
    if nvcc_path is not None:
        return nvcc_path

    # Fallback: lookup <CUDA>/bin
    cuda_path = get_cuda_path()
    if cuda_path is None:
        return None

    return shutil.which('nvcc', path=os.path.join(cuda_path, 'bin'))


def _get_rocm_path():
    # Use environment variable
    rocm_path = os.environ.get('ROCM_HOME', '')
    if os.path.exists(rocm_path):
        return rocm_path

    # The ROCm Python packages (TheRock), where `hipcc` on PATH is a
    # console-script launcher outside the ROCm tree. On Linux, only for a
    # build against them, so that a build against a system ROCm finds it as
    # before even where the packages are installed too.
    if _PLATFORM_WIN32 or _get_json_data('_rocm_sdk.json') is not None:
        rocm_path = _get_rocm_sdk_path()
        if rocm_path is not None or _PLATFORM_WIN32:
            return rocm_path

    # Resolve hipcc symlinks (distros expose /usr/bin/hipcc ->
    # /opt/rocm-X.Y/bin/hipcc via update-alternatives).
    hipcc_path = shutil.which('hipcc')
    if hipcc_path is not None:
        return os.path.dirname(
            os.path.dirname(os.path.realpath(hipcc_path)))

    # Use typical path
    if os.path.exists('/opt/rocm'):
        return '/opt/rocm'

    return None


def _get_rocm_sdk_path():
    # `hipconfig` is a console script of the ROCm Python packages; also look
    # next to the running interpreter, which works without activating the
    # environment. It reports the devel root when `rocm[devel]` is installed,
    # and the core package otherwise. On Linux, only the interpreter's own
    # scripts directory is searched, so that a system ROCm is still found
    # through `hipcc` as before.
    scripts = sysconfig.get_path('scripts')
    if _PLATFORM_WIN32:
        hipconfig = (shutil.which('hipconfig') or
                     shutil.which('hipconfig', path=scripts))
    else:
        hipconfig = shutil.which('hipconfig', path=scripts)
    if hipconfig is None:
        return None
    try:
        out = subprocess.check_output(
            [hipconfig, '--rocmpath'], universal_newlines=True,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.CalledProcessError):
        return None
    rocm_path = out.strip()
    return rocm_path if os.path.isdir(rocm_path) else None


@functools.cache
def _get_rocm_sdk_include_dirs() -> tuple[str, ...]:
    # The rocThrust, rocPRIM and hipCUB headers that a build against the ROCm
    # Python packages copies from their development package.
    rocm_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '.data', 'rocm')
    return tuple(sorted(glob.glob(os.path.join(rocm_dir, '*', 'include'))))


def _get_hipcc_path():
    # TODO(leofang): Introduce an env var HIPCC?

    # Lookup <ROCM>/bin
    rocm_path = get_rocm_path()
    if rocm_path is None:
        return None

    return shutil.which('hipcc', path=os.path.join(rocm_path, 'bin'))


def _get_cub_path():
    # runtime discovery of CUB headers
    from cupy_backends.cuda.api import runtime
    current_dir = os.path.dirname(os.path.abspath(__file__))

    if not runtime.is_hip:
        if os.path.isdir(
                os.path.join(current_dir, '_core/include/cupy/_cccl/cub')):
            _cub_path = '<bundle>'
        else:
            _cub_path = None
    else:
        # the bundled CUB does not work in ROCm
        rocm_path = get_rocm_path()
        if any(os.path.isdir(os.path.join(include_dir, 'hipcub'))
               for include_dir in _get_rocm_sdk_include_dirs()) or (
                rocm_path is not None and os.path.isdir(
                    os.path.join(rocm_path, 'include/hipcub'))):
            # use hipCUB
            _cub_path = '<ROCm>'
        else:
            _cub_path = None
    return _cub_path


def _setup_win32_dll_directory():
    # Setup DLL directory to load CUDA Toolkit libs and shared libraries
    # added during the build process.
    if sys.platform.startswith('win32'):
        depends = _get_json_data('_depends.json')
        if depends is not None and _is_win32_hip_build(depends):
            # ROCm DLLs are set up by _setup_win32_hip_dll_directory().
            return

        # see _can_attempt_preload()
        config = get_preload_config()
        is_conda = (config is not None and (config['packaging'] == 'conda'))

        # Path to the CUDA Toolkit binaries
        cuda_path = get_cuda_path()
        if cuda_path is not None:
            if is_conda:
                cuda_bin_path = cuda_path
            else:
                cuda_bin_path = os.path.join(cuda_path, 'bin')
        else:
            cuda_bin_path = None
            if not is_conda:
                warnings.warn(
                    'CUDA path could not be detected.'
                    ' Set CUDA_PATH environment variable if CuPy '
                    'fails to load.')
        _log('CUDA_PATH: {}'.format(cuda_path))

        # Path to shared libraries in wheel
        wheel_libdir = os.path.join(
            get_cupy_install_path(), 'cupy', '.data', 'lib')
        if os.path.isdir(wheel_libdir):
            _log('Wheel shared libraries: {}'.format(wheel_libdir))
        else:
            _log('Not wheel distribution ({} not found)'.format(
                wheel_libdir))
            wheel_libdir = None

        if (3, 8) <= sys.version_info:
            if cuda_bin_path is not None:
                _log('Adding DLL search path: {}'.format(cuda_bin_path))
                os.add_dll_directory(cuda_bin_path)
                machine = platform.machine().lower()
                cuda_bin_arch = (
                    'arm64' if machine in ('arm64', 'aarch64') else 'x64')
                cuda_bin_arch_path = os.path.join(
                    cuda_bin_path, cuda_bin_arch)
                if os.path.exists(cuda_bin_arch_path):
                    _log('Adding DLL search path (for CUDA 13): '
                         f'{cuda_bin_arch_path}')
                    os.add_dll_directory(cuda_bin_arch_path)
            if wheel_libdir is not None:
                _log('Adding DLL search path: {}'.format(wheel_libdir))
                os.add_dll_directory(wheel_libdir)
        else:
            # Users are responsible for adding `%CUDA_PATH%/bin` to PATH.
            if wheel_libdir is not None:
                _log('Adding to PATH: {}'.format(wheel_libdir))
                path = os.environ.get('PATH', '')
                os.environ['PATH'] = wheel_libdir + os.pathsep + path


def get_cupy_install_path():
    # Path to the directory where the package is installed.
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..'))


def get_cupy_cuda_lib_path():
    """Returns the directory where CUDA external libraries are installed.

    This environment variable only affects wheel installations.

    Shared libraries are looked up from
    `$CUPY_CUDA_LIB_PATH/$CUDA_VER/$LIB_NAME/$LIB_VER/{lib,lib64,bin}`,
    e.g., `~/.cupy/cuda_lib/11.2/nccl/2.8.0/lib64/libnccl.so.2.8.0`.

    The default $CUPY_CUDA_LIB_PATH is `~/.cupy/cuda_lib`.
    """
    cupy_cuda_lib_path = os.environ.get('CUPY_CUDA_LIB_PATH', None)
    if cupy_cuda_lib_path is None:
        return os.path.expanduser('~/.cupy/cuda_lib')
    return os.path.abspath(cupy_cuda_lib_path)


def get_preload_config() -> dict[str, Any] | None:
    global _preload_config
    if _preload_config is None:
        _preload_config = _get_json_data('_wheel.json')
    return _preload_config


def _get_json_data(name: str) -> dict[str, Any] | None:
    config_path = os.path.join(
        get_cupy_install_path(), 'cupy', '.data', name)
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        return json.load(f)


def _can_attempt_preload(lib: str) -> bool:
    """Returns if the preload can be attempted."""

    config = get_preload_config()
    if (config is None) or (config['packaging'] == 'conda'):
        # We don't do preload if CuPy is installed from Conda-Forge, as we
        # cannot guarantee the version pinned in _wheel.json, which is
        # encoded in config[lib]['filenames'], is always available on
        # Conda-Forge. See here for the configuration files used in
        # Conda-Forge distributions.
        # https://github.com/conda-forge/cupy-feedstock/blob/master/recipe/preload_config/
        _log(f'Not preloading {lib} as this is not a pip wheel installation')
        return False

    if lib not in _preload_libs:
        raise AssertionError(f'Unknown preload library: {lib}')

    if lib not in config:
        _log(f'Preload {lib} not configured in wheel')
        return False

    if _preload_libs[lib] is not None:
        _log(f'Preload already attempted: {lib}')
        return False

    return True


def _preload_library(lib):
    """Preload dependent shared libraries.

    The preload configuration file (cupy/.data/_wheel.json) will be added
    during the wheel build process.
    """

    _log(f'Preloading triggered for library: {lib}')

    if not _can_attempt_preload(lib):
        return
    _preload_libs[lib] = {}

    # Starting here, we assume exeucting on CUDA.
    from cuda.pathfinder import (
        load_nvidia_dynamic_lib, DynamicLibNotFoundError)
    try:
        loaded_dl = load_nvidia_dynamic_lib(lib)
    except DynamicLibNotFoundError as e:
        # Note: This is very noisy. We might want to consider printing the
        # exception only when turning on the verbose mode.
        _log(f'{lib} could not be loaded by cuda-pathfinder: {e}')
    else:
        _preload_libs[lib]['pathfinder'] = loaded_dl
        _log(f'{lib} is loaded by cuda-pathfinder: {loaded_dl}')
        return

    # Use CuPy's existing preload mechanism as fallback. For example, this is
    # needed when a library is installed via CuPy's installer tool.
    config = get_preload_config()
    cuda_version = config['cuda']
    _log('CuPy wheel package built for CUDA {}'.format(cuda_version))

    cupy_cuda_lib_path = get_cupy_cuda_lib_path()
    _log('CuPy CUDA library directory: {}'.format(cupy_cuda_lib_path))

    version = config[lib]['version']
    filenames = config[lib]['filenames']
    for filename in filenames:
        _log(f'Looking for {lib} version {version} ({filename})')

        # "lib": cuTENSOR (Linux/Windows) / NCCL (Linux)
        # "lib64": NCCL (Linux)
        # "bin": NCCL (Windows)
        libpath_cands = [
            os.path.join(
                cupy_cuda_lib_path, config['cuda'], lib, version, x,
                filename)
            for x in ['lib', 'lib64', 'bin']]
        if lib == 'cutensor':
            min_pypi_version = config[lib]['min_pypi_version']
            libpath_cands = (
                _get_cutensor_from_wheel(min_pypi_version, config['cuda']) +
                libpath_cands)
        elif lib == 'nccl':
            min_pypi_version = config[lib]['min_pypi_version']
            libpath_cands = (
                _get_nccl_from_wheel(min_pypi_version, config['cuda']) +
                libpath_cands)

        for libpath in libpath_cands:
            if not os.path.exists(libpath):
                _log('Rejected candidate (not found): {}'.format(libpath))
                continue

            try:
                _log(f'Trying to load {libpath}')
                # Keep reference to the preloaded module.
                _preload_libs[lib][libpath] = ctypes.CDLL(libpath)
                _log('Loaded')
                break
            except Exception as e:
                e_type = type(e).__name__  # NOQA
                msg = (
                    f'CuPy failed to preload library ({libpath}): '
                    f'{e_type} ({e})')
                _log(msg)
                warnings.warn(msg)
        else:
            _log('File {} could not be found'.format(filename))

            # Lookup library with fully-qualified version (e.g.,
            # `libnccl.so.X.Y.Z`).
            _log(f'Trying to load {filename} from default search path')
            try:
                _preload_libs[lib][filename] = ctypes.CDLL(filename)
                _log('Loaded')
            except Exception as e:
                # Fallback to the standard shared library lookup which only
                # uses the major version (e.g., `libnccl.so.X`).
                _log(f'Library {lib} could not be preloaded: {e}')


def _parse_version(version: str) -> tuple[int, int, int]:
    parts = re.split(r'[^\d]', version, maxsplit=3)
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) >= 2 else 0
    patch = int(parts[2]) if len(parts) >= 3 else 0
    return major, minor, patch


def _find_compatible_wheel(
        package_prefix: str, version: str, cuda: str
) -> importlib.metadata.Distribution | None:
    """
    Returns the distribution of the given package name and version
    installed via pip (e.g., cutensor-cuXX).
    If the package is not found or incompatible, returns None.
    """
    cuda_major_ver, _ = cuda.split('.')
    pkg = f'{package_prefix}-cu{cuda_major_ver}'
    try:
        dist = importlib.metadata.distribution(pkg)
    except importlib.metadata.PackageNotFoundError:
        _log(f'{package_prefix} wheel package ({pkg}) not installed')
        return None

    actual = _parse_version(dist.version)
    expected = _parse_version(version)
    is_compatible = (
        actual[0] == expected[0] and
        (
            actual[1] > expected[1] or
            (actual[1] == expected[1] and actual[2] >= expected[2])
        )
    )
    if not is_compatible:
        _log(f'{package_prefix} wheel package ({pkg}) incompatible: '
             f'expected {version}, found {dist.version}')
        return None
    _log(f'{package_prefix} wheel package ({pkg}) found: {dist.version}')
    return dist


def _get_cutensor_from_wheel(version: str, cuda: str) -> list[str]:
    """
    Returns the list of shared library path candidates for cuTENSOR
    installed via Pip (cutensor-cuXX package).
    """
    dist = _find_compatible_wheel('cutensor', version, cuda)
    if dist is None:
        return []
    if sys.platform == 'linux':
        shared_libs = [
            dist.locate_file(
                f'cutensor/lib/libcutensor.so.{version.split(".")[0]}'
            ),
            dist.locate_file(
                f'cutensor/lib/libcutensorMg.so.{version.split(".")[0]}'
            ),
        ]
    else:
        shared_libs = [
            dist.locate_file('cutensor\\bin\\cutensor.dll'),
            dist.locate_file('cutensor\\bin\\cutensorMg.dll'),
        ]
    return [str(lib) for lib in shared_libs]


def _get_nccl_from_wheel(version: str, cuda: str) -> list[str]:
    """
    Returns the list of shared library path candidates for NCCL
    installed via Pip (nvidia-nccl-cuXX package).
    """
    if sys.platform != 'linux':
        return []
    dist = _find_compatible_wheel('nvidia-nccl', version, cuda)
    if dist is None:
        return []
    shared_libs = [
        dist.locate_file(
            f'nvidia/nccl/lib/libnccl.so.{version.split(".")[0]}'
        ),
    ]
    return [str(lib) for lib in shared_libs]


def _preload_warning(lib, exc):
    config = get_preload_config()
    if config is None or lib not in config:
        return

    if config['packaging'] == 'pip':
        cuda = config['cuda']
        cuda_major = cuda.split('.')[0]
        if lib == 'cutensor':
            version = config['cutensor']['min_pypi_version']
            major = _parse_version(version)[0]
            cmd = f'pip install "cutensor-cu{cuda_major}>={version},<{major+1}"'  # NOQA
        elif lib == 'nccl':
            version = config['nccl']['min_pypi_version']
            major = _parse_version(version)[0]
            cmd = f'pip install "nvidia-nccl-cu{cuda_major}>={version},<{major+1}"'  # NOQA
        else:
            raise AssertionError(f'Unknown library: {lib}')
    elif config['packaging'] == 'conda':
        cmd = f'conda install -c conda-forge {lib}'
    else:
        raise AssertionError
    warnings.warn(f'''
{lib} library could not be loaded.

Reason: {type(exc).__name__} ({str(exc)})

You can install the library by:
  $ {cmd}
''')


@functools.cache
def _hipcc_include_probe() -> tuple[str, ...] | None:
    # Returns hipcc's include search list, or None when hipcc cannot run its
    # preprocessor, e.g., on a system with no C/C++ standard library headers.
    hipcc = get_hipcc_path() or "hipcc"
    # Only the include search list is needed, which does not depend on the
    # device library (absent from the ROCm Python packages without devel).
    cmd = [hipcc, "-nogpulib", "-x", "hip", "-E", "-v", os.devnull]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None

    matches = re.search(
        r"#include <\.\.\.> search starts here:\n(.*?)\nEnd of search list.",
        proc.stderr,
        re.S,
    )
    if matches is None:
        return None

    include_paths = matches.group(1).splitlines()

    # The compilers add the header directories of their own clang. Passing
    # those of hipcc's clang to hiprtc as well breaks the C++ standard headers
    # when the two are different copies, e.g., the core and devel ROCm Python
    # packages.
    return tuple(
        include_path.strip()
        for include_path in include_paths
        if include_path.strip() and
        not _is_clang_resource_include_dir(include_path.strip())
    )


_hipcc_include_probe_failed = (
    'Could not find the default include directories of hipcc. hipcc needs '
    'the system C/C++ headers (install g++ or gcc-c++).')


@functools.cache
def _get_hipcc_include_dirs() -> tuple[str, ...]:
    include_dirs = _hipcc_include_probe()
    if include_dirs is None:
        raise RuntimeError(_hipcc_include_probe_failed)
    return include_dirs


@functools.cache
def _get_hiprtc_include_options() -> tuple[str, ...]:
    include_dirs = _hipcc_include_probe()
    if include_dirs is not None:
        return tuple(f"-I{include_dir}" for include_dir in include_dirs)
    if _PLATFORM_WIN32:
        raise RuntimeError(_hipcc_include_probe_failed)
    # No system C++ standard library: use the libc++ headers of the ROCm LLVM.
    # Without -stdlib=libc++, hiprtc searches them after its builtin headers
    # and /usr/include, where they do not work. libc++'s <cassert> needs a C
    # library assert.h, which CuPy supplies.
    rocm_path = get_rocm_path()
    if rocm_path is None or not os.path.isdir(os.path.join(
            rocm_path, 'lib', 'llvm', 'include', 'c++', 'v1')):
        raise RuntimeError(_hipcc_include_probe_failed)
    libc = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '_core', 'include', 'cupy', '_hiprtc_libc')
    return ('-stdlib=libc++', f'-I{libc}')


def _is_clang_resource_include_dir(path: str) -> bool:
    # <llvm>/lib/clang/<version>/include, and its cuda_wrappers subdirectory
    parts = os.path.normpath(path).replace('\\', '/').split('/')
    if parts[-1] == 'cuda_wrappers':
        parts = parts[:-1]
    return (len(parts) >= 4 and parts[-1] == 'include' and
            parts[-3] == 'clang' and parts[-4] == 'lib')


_win32_dll_directories: list[Any] = []

_win32_rocm_not_found = (
    'CuPy is built for ROCm, but the ROCm installation could not be found. '
    'Set the ROCM_HOME environment variable to the ROCm root directory '
    '(printed by `rocm-sdk path --root`), or put `hipconfig` on PATH.')


def _is_win32_hip_build(depends: dict[str, Any]) -> bool:
    return any(
        name.lower().startswith('amdhip64') for name in depends['depends'])


def _setup_win32_hip_dll_directory():
    """Makes the ROCm DLLs loadable for a HIP build on Windows.

    Python does not search PATH for the DLLs that extension modules depend
    on, so the ROCm ``bin`` directory is added explicitly. A HIP build is
    recognized by the HIP runtime in the DLL dependency list recorded at build
    time, which keeps CUDA builds unaffected.
    """
    if not _PLATFORM_WIN32:
        return
    depends = _get_json_data('_depends.json')
    if depends is None or not _is_win32_hip_build(depends):
        return
    rocm_path = get_rocm_path()
    if rocm_path is None:
        warnings.warn(_win32_rocm_not_found)
        return
    bin_path = os.path.join(rocm_path, 'bin')
    if os.path.isdir(bin_path):
        _win32_dll_directories.append(os.add_dll_directory(bin_path))


# ROCm libraries that the extension modules link to, by their names in the
# ROCm Python packages. The rocBLAS, rocSOLVER, rocSPARSE, rocFFT and rocRAND
# libraries are loaded as dependencies of their hip* counterparts. Libraries
# that do not exist on Windows are skipped there.
_rocm_sdk_preload_libs = (
    'amdhip64', 'hiprtc', 'hipblas', 'hipfft', 'hiprand', 'hipsparse',
    'roctx64', 'roctracer64', 'rccl',
)


def _setup_rocm_sdk():
    """Loads the ROCm libraries from the ROCm Python packages.

    A build against the ROCm Python packages (TheRock) records their version
    in ``_rocm_sdk.json``. Its extension modules cannot find the ROCm
    libraries in the packages by themselves, so they are loaded before the
    first extension module is imported. Other builds are unaffected.
    """
    config = _get_json_data('_rocm_sdk.json')
    if config is None:
        return
    import rocm_sdk
    if _PLATFORM_WIN32:
        # The DLLs are split between the core and libraries packages.
        dirs = {str(path.parent) for path in rocm_sdk.find_libraries(
            *_rocm_sdk_preload_libs)}
        for path in sorted(dirs):
            _win32_dll_directories.append(os.add_dll_directory(path))
    major, minor = config['version'].split('.')[:2]
    rocm_sdk.initialize_process(
        preload_shortnames=list(_rocm_sdk_preload_libs),
        check_version=f'{major}.{minor}.*')


def _detect_duplicate_installation():
    # List of CuPy packages that cannot co-exist.
    # Outdated ones can be removed once we drop support for Python version
    # supported by that package.
    known = (
        'cupy',
        'cupy-cuda12x',
        'cupy-cuda13x',
        'cupy-rocm-7-0',
        'cupy-rocm-7-1',
        'cupy-rocm-7-14',

        # EOL - latest Python supported: 3.13
        'cupy-cuda11x',

        # EOL - latest Python supported: 3.12
        'cupy-cuda102',
        'cupy-cuda110',
        'cupy-cuda111',
        'cupy-rocm-4-3',
        'cupy-rocm-5-0',

        # EOL - latest Python supported: 3.10
        'cupy-cuda112',
        'cupy-cuda113',
        'cupy-cuda114',
        'cupy-cuda115',
        'cupy-cuda116',
        'cupy-cuda117',
        'cupy-rocm-4-0',
        'cupy-rocm-4-2',

        # Known forks that cannot coexist with official CuPy installations.
        'amd-cupy',
    )
    cupy_installed = []
    for k in known:
        try:
            importlib.metadata.distribution(k)
            cupy_installed.append(k)
        except importlib.metadata.PackageNotFoundError:
            pass
    # ROCm packages for any ROCm version, named cupy-rocm-<major>-<minor>.
    for dist in importlib.metadata.distributions():
        name = re.sub(r'[-_.]+', '-', dist.metadata.get('Name', '')).lower()
        if (re.fullmatch(r'cupy-rocm-[0-9]+-[0-9]+', name) and
                name not in cupy_installed):
            cupy_installed.append(name)

    if 1 < len(cupy_installed):
        cupy_packages_list = ', '.join(sorted(cupy_installed))
        warnings.warn(f'''
--------------------------------------------------------------------------------

  CuPy may not function correctly because multiple CuPy packages are installed
  in your environment:

    {cupy_packages_list}

  Follow these steps to resolve this issue:

    1. For all packages listed above, run the following command to remove all
       existing CuPy installations:

         $ pip uninstall <package_name>

      If you previously installed CuPy via conda, also run the following:

         $ conda uninstall cupy

    2. Install the appropriate CuPy package.
       Refer to the Installation Guide for detailed instructions.

         https://docs.cupy.dev/en/stable/install.html

--------------------------------------------------------------------------------
''')


def _diagnose_import_error() -> str:
    # TODO(kmaehashi): provide better diagnostics.
    msg = '''\
Failed to import CuPy.

If you installed CuPy via wheels (cupy-cudaXXX or cupy-rocm-X-X), make sure that the package matches with the version of CUDA or ROCm installed.

On Linux, you may need to set LD_LIBRARY_PATH environment variable depending on how you installed CUDA/ROCm.
On Windows, try setting CUDA_PATH environment variable.

Check the Installation Guide for details:
  https://docs.cupy.dev/en/latest/install.html'''  # NOQA

    if sys.platform == 'win32':
        try:
            msg += _diagnose_win32_dll_load()
        except Exception as e:
            msg += (
                '\n\nThe cause could not be identified: '
                f'{type(e).__name__}: {e}'
            )

    return msg


def _diagnose_win32_dll_load() -> str:
    depends = _get_json_data('_depends.json')
    if depends is None:
        return ''

    from ctypes import wintypes
    kernel32 = ctypes.CDLL('kernel32')
    kernel32.GetModuleFileNameW.argtypes = [
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD]
    kernel32.GetModuleFileNameW.restype = wintypes.DWORD

    # Show dependents in similar form of ldd on Linux.
    lines = ['', '']
    if _is_win32_hip_build(depends):
        rocm_path = get_rocm_path()
        lines.append(f'ROCm Path: {rocm_path}')
        if rocm_path is None:
            lines.append(_win32_rocm_not_found)
    else:
        lines.append(f'CUDA Path: {get_cuda_path()}')
    lines.append('DLL dependencies:')
    filepath = ctypes.create_unicode_buffer(2**15)
    for name in depends['depends']:
        try:
            dll = ctypes.CDLL(name)
            kernel32.GetModuleFileNameW(dll._handle, filepath, len(filepath))
            lines.append(f'  {name} -> {filepath.value}')
        except FileNotFoundError:
            lines.append(f'  {name} -> not found')
        except Exception as e:
            lines.append(f'  {name} -> error ({type(e).__name__}: {e})')

    return '\n'.join(lines)
