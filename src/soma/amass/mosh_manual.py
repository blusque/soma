# -*- coding: utf-8 -*-
#
# Copyright (C) 2021 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#
# If you use this code in a research publication please cite the following:
#
# @inproceedings{SOMA:ICCV:2021,
#   title = {{SOMA}: Solving Optical MoCap Automatically},
#   author = {Ghorbani, Nima and Black, Michael J.},
#   booktitle = {Proceedings of IEEE/CVF International Conference on Computer Vision (ICCV)},
#   month = oct,
#   year = {2021},
#   doi = {},
#   month_numeric = {10}}
#
# You can find complementary content at the project website: https://soma.is.tue.mpg.de/
#
# Code Developed by:
# Nima Ghorbani <https://nghorbani.github.io/>
# While at Max-Planck Institute for Intelligent Systems, Tübingen, Germany
#
# 2021.06.18
import os
import os.path as osp
import sys
import types
import importlib
import importlib.util

from human_body_prior.tools.omni_tools import get_support_data_dir
from loguru import logger
from omegaconf import OmegaConf

def _require_exists(path: str, what: str) -> None:
    if not osp.exists(path):
        raise FileNotFoundError(f"Missing {what}: {path}")


def get_support_files_dir(_file: str) -> str:
    """Return repo-level support_files directory (no fallback search)."""
    root_dir = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(_file)))))
    support_files_dir = osp.join(root_dir, 'support_files')
    _require_exists(support_files_dir, 'support_files directory')
    return support_files_dir


def _maybe_add_psbody_smpl_to_syspath() -> None:
    """Optionally extend sys.path so `psbody.smpl` can be found.

    If you have the SMPL fast-derivatives package as a folder containing a
    `psbody/` directory, set `PSBODY_SMPL_DIR` to that folder.
    """

    candidate = os.environ.get('PSBODY_SMPL_DIR')
    if candidate and osp.isdir(candidate):
        sys.path.insert(0, candidate)


_maybe_add_psbody_smpl_to_syspath()


def _fixup_psbody_namespace_path() -> None:
    """Make manually-extracted `site-packages/psbody/smpl` importable.

    In this env, `psbody` is provided by `psbody_mesh` as an egg + namespace
    package. If you manually extract another `psbody/` tree into
    `site-packages/psbody/` (e.g. SMPL fast-derivatives), Python will *not*
    automatically merge it into the already-imported `psbody` module.

    We extend `psbody.__path__` so `import psbody.smpl` can resolve.
    """

    try:
        psbody_mod = importlib.import_module('psbody')
    except Exception:
        return

    pyver = f'python{sys.version_info.major}.{sys.version_info.minor}'
    candidate_roots = []

    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix:
        candidate_roots.append(osp.join(conda_prefix, 'lib', pyver, 'site-packages', 'psbody'))

    candidate_roots.append(osp.join(sys.prefix, 'lib', pyver, 'site-packages', 'psbody'))

    for candidate in candidate_roots:
        if osp.isdir(candidate) and hasattr(psbody_mod, '__path__'):
            if candidate not in psbody_mod.__path__:
                psbody_mod.__path__.append(candidate)


_fixup_psbody_namespace_path()

def _bootstrap_psbody_mesh_headless() -> None:
    """Prevent `from psbody.mesh import Mesh` from importing OpenGL.

    `psbody.mesh.__init__` imports `meshviewer` which imports PyOpenGL/GLUT.
    On headless machines (no X/GL context), that can error or hang.

    We pre-create a lightweight `psbody.mesh` package module exposing `Mesh`
    by importing `psbody.mesh.mesh` directly, without executing the original
    `psbody.mesh.__init__`.
    """

    if 'psbody.mesh' in sys.modules:
        return

    # MoSh++ imports some optional tooling that depends on pytorch3d.
    # On many setups (especially Python 3.7 / CPU-only), pytorch3d is not
    # available. Stub it so imports succeed; any code path that truly needs
    # it will raise a clear error.
    if importlib.util.find_spec('pytorch3d') is None and 'pytorch3d' not in sys.modules:
        pytorch3d_mod = types.ModuleType('pytorch3d')
        structures_mod = types.ModuleType('pytorch3d.structures')

        class _MissingPytorch3D:
            def __init__(self, *args, **kwargs):
                raise ModuleNotFoundError(
                    'pytorch3d is required for this functionality but is not installed.'
                )

        structures_mod.Meshes = _MissingPytorch3D
        pytorch3d_mod.structures = structures_mod
        sys.modules['pytorch3d'] = pytorch3d_mod
        sys.modules['pytorch3d.structures'] = structures_mod

    spec = importlib.util.find_spec('psbody.mesh')
    if spec is None or not spec.submodule_search_locations:
        return

    mesh_pkg_dir = next(iter(spec.submodule_search_locations), None)
    if not mesh_pkg_dir:
        return

    # Ensure `psbody` is imported normally (it's a namespace package).
    # Creating our own module object here can break discovery of other
    # distributions that also contribute to the `psbody.*` namespace.
    try:
        importlib.import_module('psbody')
    except Exception:
        if 'psbody' not in sys.modules:
            psbody_mod = types.ModuleType('psbody')
            psbody_mod.__path__ = [osp.dirname(mesh_pkg_dir)]
            sys.modules['psbody'] = psbody_mod

    mesh_mod = types.ModuleType('psbody.mesh')
    mesh_mod.__path__ = [mesh_pkg_dir]
    sys.modules['psbody.mesh'] = mesh_mod

    # Provide a stub MeshViewer module to avoid importing PyOpenGL/GLUT.
    # MoSh++ imports MeshViewer for optional visualization; it isn't required
    # for non-interactive runs.
    if 'psbody.mesh.meshviewer' not in sys.modules:
        meshviewer_stub = types.ModuleType('psbody.mesh.meshviewer')

        def _test_for_opengl() -> bool:
            return False

        class _HeadlessMeshViewer:
            def __init__(self, *args, **kwargs):
                raise RuntimeError(
                    'psbody.mesh.meshviewer is not available in headless mode. '
                    'If you need interactive visualization, run with a working OpenGL context '
                    '(X/GLX, EGL, or OSMesa) and install the appropriate system/conda GL stack.'
                )

        meshviewer_stub.MeshViewer = _HeadlessMeshViewer
        meshviewer_stub.MeshViewers = _HeadlessMeshViewer
        meshviewer_stub.test_for_opengl = _test_for_opengl
        sys.modules['psbody.mesh.meshviewer'] = meshviewer_stub

    try:
        mesh_submodule = importlib.import_module('psbody.mesh.mesh')
        mesh_mod.Mesh = mesh_submodule.Mesh
    except Exception as exc:
        # If anything goes wrong, remove our shim so the original import path
        # (and its error) is preserved.
        sys.modules.pop('psbody.mesh.meshviewer', None)
        sys.modules.pop('psbody.mesh', None)
        raise exc


_bootstrap_psbody_mesh_headless()


def _require_psbody_smpl() -> None:
    # Retry after attempting to merge any manually-extracted psbody trees.
    _fixup_psbody_namespace_path()
    if importlib.util.find_spec('psbody.smpl') is None:
        raise ModuleNotFoundError(
            "No module named 'psbody.smpl'. MoSh++ requires the SMPL fast-derivatives package "
            "(psbody.smpl.fast_derivatives).\n\n"
            "Fix: obtain the 'smpl-fast-derivatives' folder from the SOMA/MoSh++ authors (it is "
            "not published on PyPI), and make sure Python can import it as psbody.smpl.\n\n"
            "Common options:\n"
            "  1) Export PSBODY_SMPL_DIR to the directory that contains a top-level 'psbody/' folder, e.g.:\n"
            "     export PSBODY_SMPL_DIR=/path/to/smpl-fast-derivatives\n"
            "  2) Install it into the current conda env so it lands under site-packages/psbody/smpl.\n"
        )


_require_psbody_smpl()


from moshpp.mosh_head import MoSh
from moshpp.mosh_head import run_moshpp_once
# from soma.render.blender_tools import prepare_render_cfg
# from soma.render.blender_tools import render_mosh_once
from soma.tools.parallel_tools import run_parallel_jobs

ROOT_DIR = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
DATA_DIR = '/mnt/e/datasets/C3D'
SMPLX_MODELS_PATH = osp.join(get_support_files_dir(__file__), 'models')

def mosh_manual(
        mocap_fnames: list,
        mosh_cfg: dict = None,
        render_cfg: dict = None,
        parallel_cfg: dict = None,
        **kwargs):
    if parallel_cfg is None: parallel_cfg = {}
    if mosh_cfg is None: mosh_cfg = {}
    if render_cfg is None: render_cfg = {}

    run_tasks = kwargs.get('run_tasks', ['mosh', 'render'])

    only_stagei = kwargs.get('only_stagei', False)
    fast_dev_run = kwargs.get('fast_dev_run', False)
    determine_shape_for_each_seq = kwargs.get('determine_shape_for_each_seq', False)

    subject_hint = None
    if mocap_fnames:
        try:
            subject_hint = osp.basename(osp.dirname(mocap_fnames[0]))
        except Exception:
            subject_hint = None

    app_support_dir = get_support_data_dir(__file__)

    # Strict support asset paths (no fallback search / auto-generation).
    support_files_dir = get_support_files_dir(__file__)
    _require_exists(osp.join(support_files_dir, 'smplx', 'neutral', 'model.pkl'), 'SMPL-X neutral model.pkl')
    _require_exists(osp.join(support_files_dir, 'smplx', 'male', 'model.pkl'), 'SMPL-X male model.pkl')
    _require_exists(osp.join(support_files_dir, 'smplx', 'female', 'model.pkl'), 'SMPL-X female model.pkl')
    _require_exists(osp.join(support_files_dir, 'smplx', 'pose_hand_prior.npz'), 'SMPL-X pose_hand_prior.npz')
    _require_exists(osp.join(support_files_dir, 'smplx', 'pose_body_prior.pkl'), 'SMPL-X pose_body_prior.pkl')
    _require_exists(osp.join(support_files_dir, 'ssm_head_marker_corr.npz'), 'ssm_head_marker_corr.npz')

    fname_filter = kwargs.get('fname_filter', None)

    mosh_jobs = []
    render_jobs = []
    exclude_mosh_job_keys = []

    if fast_dev_run:
        logger.info('fast_dev_run enabled: only processing first 3 mocap files.')
        mocap_fnames = mocap_fnames[:3]

    logger.info(
        'Preparing jobs (per subject call): subject={}, mocaps={}, run_tasks={}, only_stagei={}, determine_shape_for_each_seq={}, fname_filter={}',
        subject_hint,
        len(mocap_fnames),
        run_tasks,
        only_stagei,
        determine_shape_for_each_seq,
        fname_filter,
    )

    num_filtered_out = 0
    num_skipped_stagei_exists = 0
    num_stageii_exists = 0
    num_render_already_done = 0
    num_mosh_job_submitted = 0
    num_render_job_submitted = 0
    for mocap_fname in mocap_fnames:

        if fname_filter and not sum([i in mocap_fname for i in fname_filter]):
            num_filtered_out += 1
            logger.debug('Filtered out by fname_filter: {}', mocap_fname)
            continue  # 没有找到就跳过

        mocap_key = '_'.join(mocap_fname.split('/')[-3:-1])

        persubject_marker_layout = kwargs.get('persubject_marker_layout', False)
        mosh_job = mosh_cfg.copy()
        mosh_job.update({
            'mocap.fname': mocap_fname,
            # Required for MoSh++ OmegaConf interpolations like ${dirs.support_base_dir}.
            'dirs.support_base_dir': support_files_dir,
        })
        # 没有在subject之前使用不同的marker的话这个可以忽略
        if persubject_marker_layout:
            # todo: do we need to pick the mocaps to produce the layout here?
            mosh_job.update({
                'dirs.marker_layout_fname': '${dirs.work_base_dir}/${mocap.ds_name}/${mocap.ds_name}_${mocap.subject_name}_${surface_model.type}.json',
            })

        cur_mosh_cfg = MoSh.prepare_cfg(**mosh_job.copy())

        if only_stagei and osp.exists(cur_mosh_cfg.dirs.stagei_fname):
            num_skipped_stagei_exists += 1
            logger.debug('Skip (only_stagei and stagei exists): {}', cur_mosh_cfg.dirs.stagei_fname)
            continue  # 如果是只处理第一阶段并且第一阶段已经有了的话就跳过

        mosh_job.update({
            'runtime.stagei_only': only_stagei,
        })  # 这个是原来的代码没有的，他们似乎忘记传only_stagei的参数了，导致后面的流程并不受only_stagei的控制，我修改了这一点。

        if mocap_key not in exclude_mosh_job_keys and not osp.exists(cur_mosh_cfg.dirs.stageii_fname):
            mosh_jobs.append(mosh_job.copy())
            num_mosh_job_submitted += 1
            if not osp.exists(cur_mosh_cfg.dirs.stagei_fname) and not determine_shape_for_each_seq:
                exclude_mosh_job_keys.append(mocap_key)
            continue

        if osp.exists(cur_mosh_cfg.dirs.stageii_fname):
            render_job = render_cfg.copy()
            num_stageii_exists += 1
            render_job.update({
                'mesh.mosh_stageii_pkl_fnames': [cur_mosh_cfg.dirs.stageii_fname],
            })
            cur_render_cfg = prepare_render_cfg(**render_job)
            if not osp.exists(cur_render_cfg.dirs.mp4_out_fname):
                render_jobs.append(render_job)

                num_render_job_submitted += 1
            else:
                num_render_already_done += 1
                logger.debug('Skip render (mp4 exists): {}', cur_render_cfg.dirs.mp4_out_fname)

    logger.info(
        'Job summary (per subject call): filtered_out={}, skipped_stagei_exists={}, stageii_exists={}, mosh_jobs={}, render_jobs={}, render_already_done={}',
        num_filtered_out,
        num_skipped_stagei_exists,
        num_stageii_exists,
        num_mosh_job_submitted,
        num_render_job_submitted,
        num_render_already_done,
    )
    if 'mosh' in run_tasks:
        if only_stagei and not determine_shape_for_each_seq:
            logger.info('Submitting MoSh++ jobs (stage-i is shared per subject, so typically 1 job): subject={}, jobs={}', subject_hint, len(mosh_jobs))
        else:
            logger.info('Submitting MoSh++ jobs: subject={}, jobs={}', subject_hint, len(mosh_jobs))
        base_parallel_cfg = OmegaConf.load(osp.join(app_support_dir, 'conf/parallel_conf/moshpp_parallel.yaml'))
        moshpp_parallel_cfg = OmegaConf.merge(base_parallel_cfg, OmegaConf.create(parallel_cfg))
        run_parallel_jobs(func=run_moshpp_once, jobs=mosh_jobs, parallel_cfg=moshpp_parallel_cfg)

    if 'render' in run_tasks:
        try:
            from soma.render.blender_tools import prepare_render_cfg
            from soma.render.blender_tools import render_mosh_once
        except Exception as exc:
            raise RuntimeError(
                "Render task requested but blender render helpers are unavailable. "
                "Install/enable soma.render dependencies or run with run_tasks=['mosh'] only."
            ) from exc
        logger.info('Submitting render jobs: {}', len(render_jobs))

        base_parallel_cfg = OmegaConf.load(osp.join(app_support_dir, 'conf/parallel_conf/blender_parallel.yaml'))
        render_parallel_cfg = OmegaConf.merge(base_parallel_cfg, OmegaConf.create(parallel_cfg))
        run_parallel_jobs(func=render_mosh_once, jobs=render_jobs, parallel_cfg=render_parallel_cfg)

if __name__ == '__main__':
    import sys
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fast_dev_run', action='store_true', help='If set, only process a few mocap files for testing.')
    parser.add_argument(
        '--log_level',
        default='INFO',
        help='Loguru log level (e.g., DEBUG, INFO, WARNING, ERROR).',
    )
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=str(args.log_level).upper())

    logger.info('Scanning DATA_DIR for .c3d files: {}', DATA_DIR)
    if not osp.isdir(DATA_DIR):
        logger.warning('DATA_DIR does not exist or is not a directory: {}', DATA_DIR)
        raise SystemExit(0)
    subjects_files_map = {}
    for root, _, files in os.walk(DATA_DIR):
        for file in files:
            if file.endswith('.c3d'):
                subject = root.split('/')[-1]
                if subject not in subjects_files_map:
                    subjects_files_map[subject] = []
                subjects_files_map[subject].append(osp.join(root, file))
    logger.info('Scan complete.')
    logger.debug('Subjects found: {}', list(subjects_files_map.keys()))
    logger.debug('.c3d files: {}', subjects_files_map)

    total_c3d = sum(len(v) for v in subjects_files_map.values())
    logger.info('Found subjects={}, total_c3d={}', len(subjects_files_map), total_c3d)
    if total_c3d == 0:
        logger.warning('No .c3d files found under DATA_DIR: {}', DATA_DIR)
        raise SystemExit(0)
    
    for subject, mocap_fnames in subjects_files_map.items():
        logger.info('Processing subject={}, mocaps={}', subject, len(mocap_fnames))
        mosh_manual(
            mocap_fnames=mocap_fnames,
            mosh_cfg={
                'moshpp.verbosity': 2,
                'moshpp.head_marker_corr_fname': '${dirs.support_base_dir}/ssm_head_marker_corr.npz',
                'surface_model.gender': 'neutral',
                'dirs.work_base_dir': osp.join(ROOT_DIR, 'output/mosh_manual/'),
                'surface_model.num_betas': 10,  # 我们使用10个betas参数     
            },
            parallel_cfg={
                'pool_size': 4,
                'num_workers': 4,
                'max_num_jobs': -1,
                'randonly_run_jobs': False,
                'gpu_count': 1,
                'concurrency_limits': 16,
            },
            run_tasks=[
                'mosh',
            ],
            only_stagei=True,
            fast_dev_run=args.fast_dev_run,
        )