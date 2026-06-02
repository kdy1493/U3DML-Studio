from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np


def require_open3d():
    try:
        import open3d as o3d
    except ImportError:
        print("open3d is not installed. Run: uv sync --extra torch --dev", file=sys.stderr)
        raise SystemExit(1) from None
    return o3d


def view_single(path: str | Path) -> None:
    o3d = require_open3d()
    source = Path(path)
    pcd = o3d.io.read_point_cloud(str(source))
    if pcd.is_empty():
        print(f"Empty or invalid point cloud: {source}", file=sys.stderr)
        return
    print(f"Viewing: {source} ({len(pcd.points)} points)")
    o3d.visualization.draw_geometries([pcd], window_name=source.stem, width=1280, height=720)


def view_pair(gt_path: str | Path, pred_path: str | Path) -> None:
    o3d = require_open3d()
    gt_source = Path(gt_path)
    pred_source = Path(pred_path)
    gt = o3d.io.read_point_cloud(str(gt_source))
    pred = o3d.io.read_point_cloud(str(pred_source))
    if gt.is_empty() and pred.is_empty():
        print("Both point clouds are empty.", file=sys.stderr)
        return

    print(f"GT:   {gt_source} ({len(gt.points)} points)")
    print(f"Pred: {pred_source} ({len(pred.points)} points)")

    gt_colors = np.asarray(gt.colors).copy() if gt.has_colors() else None
    pred_colors = np.asarray(pred.colors).copy() if pred.has_colors() else None
    gt_depth_colors = depth_colormap(gt)
    pred_depth_colors = depth_colormap(pred)
    state = {"sync": True, "rgb": True}

    def toggle_sync(_vis):
        state["sync"] = not state["sync"]
        print(f"Camera sync: {'ON' if state['sync'] else 'OFF'}")
        return False

    def toggle_color(_vis):
        state["rgb"] = not state["rgb"]
        if state["rgb"] and gt_colors is not None and pred_colors is not None:
            gt.colors = o3d.utility.Vector3dVector(gt_colors)
            pred.colors = o3d.utility.Vector3dVector(pred_colors)
        else:
            gt.colors = o3d.utility.Vector3dVector(gt_depth_colors)
            pred.colors = o3d.utility.Vector3dVector(pred_depth_colors)
        vis_gt.update_geometry(gt)
        vis_pred.update_geometry(pred)
        print(f"Color: {'RGB' if state['rgb'] else 'Depth jet'}")
        return False

    vis_gt = create_visualizer(o3d, gt, f"GT - {gt_source.stem}", left=50, top=100)
    vis_pred = create_visualizer(o3d, pred, f"Pred - {pred_source.stem}", left=850, top=100)
    for vis in (vis_gt, vis_pred):
        vis.register_key_callback(ord("S"), toggle_sync)
        vis.register_key_callback(ord("C"), toggle_color)

    print("Keys: S = camera sync, C = RGB/depth color")
    run_synced_visualizers([vis_gt, vis_pred], sync_enabled=lambda: state["sync"])


def view_triple(gt_path: str | Path, pred_path: str | Path, percentile: float = 95.0) -> None:
    view_triple_browser([(str(gt_path), str(pred_path))], percentile=percentile)


def view_directory(
    directory: str | Path,
    *,
    name: str | None = None,
    error_map: bool = False,
    percentile: float = 95.0,
) -> None:
    source = Path(directory)
    if not source.is_dir():
        raise ValueError(f"not a directory: {source}")

    gt_files = sorted(source.glob("*_gt.ply"))
    pred_files = sorted(source.glob("*_pred.ply"))
    gt_by_stem = {file.name.removesuffix("_gt.ply"): file for file in gt_files}
    pred_by_stem = {file.name.removesuffix("_pred.ply"): file for file in pred_files}
    stems = sorted(set(gt_by_stem) | set(pred_by_stem))
    if name is not None:
        stems = [name]

    if not stems:
        all_ply = sorted(source.glob("*.ply"))
        if not all_ply:
            raise ValueError(f"no .ply files found in {source}")
        print(f"Found {len(all_ply)} .ply file(s) — viewing sequentially (close window for next)")
        for i, f in enumerate(all_ply, 1):
            print(f"[{i}/{len(all_ply)}] {f.name}")
            view_single(f)
        return

    pairs = [(gt_by_stem[stem], pred_by_stem[stem]) for stem in stems if stem in gt_by_stem and stem in pred_by_stem]
    print(f"Found {len(stems)} stem(s): {len(pairs)} GT+Pred pair(s)")
    if error_map and pairs:
        view_triple_browser([(str(gt), str(pred)) for gt, pred in pairs], percentile=percentile)
        return

    for gt_path, pred_path in pairs:
        view_pair(gt_path, pred_path)
    for stem in stems:
        if stem in gt_by_stem and stem not in pred_by_stem:
            view_single(gt_by_stem[stem])
        if stem in pred_by_stem and stem not in gt_by_stem:
            view_single(pred_by_stem[stem])


def view_triple_browser(pairs: list[tuple[str, str]], percentile: float = 95.0, start_index: int = 0) -> None:
    if not pairs:
        return
    o3d = require_open3d()

    try:
        import open3d.visualization.gui as gui
        from open3d.visualization import rendering
    except ImportError:
        print("Open3D GUI support is not available in this installation.", file=sys.stderr)
        return

    state = {"idx": start_index % len(pairs)}
    app = gui.Application.instance
    app.initialize()

    vis = o3d.visualization.O3DVisualizer("Open3DML Error Map", 1600, 900)
    vis.show_settings = True
    vis.show_axes = True
    vis.point_size = 3
    vis.scene_shader = o3d.visualization.O3DVisualizer.UNLIT

    material = rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = 3.0

    geometry_names = ("GT", "Pred", "Error")

    def load(index: int, *, reset_camera: bool) -> None:
        state["idx"] = index % len(pairs)
        gt_path, pred_path, gt, pred, error_pcd, errors = read_pair(o3d, pairs[state["idx"]], percentile)
        if error_pcd is None or errors is None:
            return
        print_sample(state["idx"], len(pairs), gt_path, pred_path, errors, percentile)
        replace_o3dvisualizer_geometries(
            o3d,
            vis,
            geometry_names,
            (gt, pred, error_pcd),
            Path(gt_path).name.removesuffix("_gt.ply"),
            material,
        )
        if reset_camera:
            vis.reset_camera_to_default()
        vis.post_redraw()

    def next_sample(_vis) -> None:
        load(state["idx"] + 1, reset_camera=False)

    def previous_sample(_vis) -> None:
        load(state["idx"] - 1, reset_camera=False)

    def reset_camera(_vis) -> None:
        vis.reset_camera_to_default()
        vis.post_redraw()

    vis.add_action("Previous", previous_sample)
    vis.add_action("Next", next_sample)
    vis.add_action("Reset camera", reset_camera)

    load(state["idx"], reset_camera=True)
    print("O3DVisualizer: settings panel enabled. Use Actions > Previous/Next to browse samples.")
    app.add_window(vis)
    app.run()


def replace_o3dvisualizer_geometries(o3d, vis, names, pcds, stem: str, material) -> None:
    for name in names:
        try:
            vis.remove_geometry(name)
        except Exception:
            pass
    vis.clear_3d_labels()

    positioned = side_by_side_point_clouds(o3d, pcds)
    labels = (f"GT - {stem}", f"Pred - {stem}", f"Error - {stem}")
    for name, pcd, label in zip(names, positioned, labels):
        vis.add_geometry(name, pcd, material, group=stem, is_visible=True)
        center = np.asarray(pcd.get_axis_aligned_bounding_box().get_center(), dtype=np.float32)
        vis.add_3d_label(center, label)


def side_by_side_point_clouds(o3d, pcds) -> list:
    bounds = [pcd.get_axis_aligned_bounding_box() for pcd in pcds]
    max_extent = max(float(np.max(bound.get_extent())) for bound in bounds)
    spacing = max(max_extent * 1.25, 1.0)
    offsets = (-spacing, 0.0, spacing)
    result = []
    for pcd, offset in zip(pcds, offsets):
        clone = o3d.geometry.PointCloud(pcd)
        clone.translate((offset, 0.0, 0.0), relative=True)
        result.append(clone)
    return result


def view_triple_browser_legacy(pairs: list[tuple[str, str]], percentile: float = 95.0, start_index: int = 0) -> None:
    if not pairs:
        return
    o3d = require_open3d()
    layouts = split_screen_layout(3)
    idx = start_index % len(pairs)

    gt_path, pred_path, gt, pred, error_pcd, errors = read_pair(o3d, pairs[idx], percentile)
    if error_pcd is None or errors is None:
        return
    print_sample(idx, len(pairs), gt_path, pred_path, errors, percentile)

    vis_gt = create_visualizer(o3d, gt, f"GT - {Path(gt_path).stem}", *layouts[0])
    vis_pred = create_visualizer(o3d, pred, f"Pred - {Path(pred_path).stem}", *layouts[1])
    vis_error = create_visualizer(o3d, error_pcd, f"Error - {Path(gt_path).stem}", *layouts[2])
    visualizers = [vis_gt, vis_pred, vis_error]

    state = {"idx": idx, "sync": True}
    clouds = {"gt": gt, "pred": pred, "error": error_pcd}

    def load(delta: int) -> None:
        state["idx"] = (state["idx"] + delta) % len(pairs)
        new_gt_path, new_pred_path, new_gt, new_pred, new_error, new_errors = read_pair(
            o3d, pairs[state["idx"]], percentile
        )
        if new_error is None or new_errors is None:
            return
        print_sample(state["idx"], len(pairs), new_gt_path, new_pred_path, new_errors, percentile)
        swap_point_cloud(vis_gt, clouds["gt"], new_gt)
        swap_point_cloud(vis_pred, clouds["pred"], new_pred)
        swap_point_cloud(vis_error, clouds["error"], new_error)
        clouds.update({"gt": new_gt, "pred": new_pred, "error": new_error})

    def toggle_sync(_vis):
        state["sync"] = not state["sync"]
        print(f"Camera sync: {'ON' if state['sync'] else 'OFF'}")
        return False

    for vis in visualizers:
        vis.register_key_callback(ord("S"), toggle_sync)
        vis.register_key_callback(ord("N"), lambda _vis: load(1) or True)
        vis.register_key_callback(ord("n"), lambda _vis: load(1) or True)
        vis.register_key_callback(ord("P"), lambda _vis: load(-1) or True)
        vis.register_key_callback(ord("p"), lambda _vis: load(-1) or True)

    print("Keys: S = camera sync, N = next, P = previous")
    run_synced_visualizers(visualizers, sync_enabled=lambda: state["sync"])


def read_pair(o3d, pair: tuple[str, str], percentile: float):
    gt_path, pred_path = pair
    gt = o3d.io.read_point_cloud(gt_path)
    pred = o3d.io.read_point_cloud(pred_path)
    error_pcd, errors = make_error_map_pcd(gt, pred, o3d, percentile=percentile)
    return gt_path, pred_path, gt, pred, error_pcd, errors


def make_error_map_pcd(gt, pred, o3d, percentile: float = 95.0):
    gt_points = np.asarray(gt.points)
    pred_points = np.asarray(pred.points)
    if len(gt_points) != len(pred_points):
        print(f"Point count mismatch: GT {len(gt_points)} vs Pred {len(pred_points)}", file=sys.stderr)
        return None, None
    if len(gt_points) == 0:
        print("Empty point clouds.", file=sys.stderr)
        return None, None

    errors = np.linalg.norm(gt_points - pred_points, axis=1)
    vmax = np.percentile(errors, percentile)
    norm = np.clip(errors / max(vmax, 1e-8), 0, 1)
    error_pcd = o3d.geometry.PointCloud()
    error_pcd.points = gt.points
    error_pcd.colors = o3d.utility.Vector3dVector(jet_colormap(norm))
    return error_pcd, errors


def print_sample(index: int, total: int, gt_path: str, pred_path: str, errors: np.ndarray, percentile: float) -> None:
    vmax = np.percentile(errors, percentile)
    stem = Path(gt_path).name.removesuffix("_gt.ply")
    print(f"\n[{index + 1}/{total}] {stem}")
    print(f"GT:   {gt_path} ({len(errors)} points)")
    print(f"Pred: {pred_path}")
    print(
        f"Error mean={errors.mean():.4f}m median={np.median(errors):.4f}m "
        f"p{percentile:.0f}={vmax:.4f}m max={errors.max():.4f}m"
    )


def jet_colormap(values: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(values * 4 - 3), 0, 1)
    g = np.clip(1.5 - np.abs(values * 4 - 2), 0, 1)
    b = np.clip(1.5 - np.abs(values * 4 - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def depth_colormap(pcd) -> np.ndarray:
    points = np.asarray(pcd.points)
    z = points[:, 2]
    norm = np.clip((z - z.min()) / max(z.max() - z.min(), 1e-8), 0, 1)
    return jet_colormap(1.0 - norm)


def create_visualizer(o3d, pcd, title: str, left: int, top: int, width: int = 780, height: int = 720):
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=title, width=width, height=height, left=left, top=top)
    vis.add_geometry(pcd)
    option = vis.get_render_option()
    option.background_color = np.array([0.05, 0.05, 0.05])
    return vis


def run_synced_visualizers(vis_list: list, sync_enabled: Callable[[], bool]) -> None:
    previous = [get_camera_params(vis) for vis in vis_list]
    alive = True
    while alive:
        for vis in vis_list:
            if not vis.poll_events():
                alive = False
                break
            vis.update_renderer()
        if not alive:
            break
        if not sync_enabled():
            previous = [get_camera_params(vis) for vis in vis_list]
            continue
        current = [get_camera_params(vis) for vis in vis_list]
        for index, params in enumerate(current):
            if camera_changed(params, previous[index]):
                for other_index, vis in enumerate(vis_list):
                    if other_index != index:
                        set_camera_params(vis, params)
                        vis.update_renderer()
                previous = [params] * len(vis_list)
                break
        else:
            previous = current
    for vis in vis_list:
        vis.destroy_window()


def swap_point_cloud(vis, old_pcd, new_pcd) -> None:
    vis.remove_geometry(old_pcd, reset_bounding_box=False)
    vis.add_geometry(new_pcd, reset_bounding_box=False)


def get_camera_params(vis):
    return vis.get_view_control().convert_to_pinhole_camera_parameters()


def set_camera_params(vis, params) -> None:
    vis.get_view_control().convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)


def camera_changed(a, b) -> bool:
    return not np.allclose(a.extrinsic, b.extrinsic, atol=1e-10)


def split_screen_layout(n: int) -> list[tuple[int, int, int, int]]:
    left, top, screen_width, screen_height = screen_rect()
    panel_width = screen_width // n
    panel_height = max(screen_height - 80, 480)
    return [
        (left + i * panel_width, top + 40, panel_width if i < n - 1 else screen_width - panel_width * (n - 1), panel_height)
        for i in range(n)
    ]


def screen_rect() -> tuple[int, int, int, int]:
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
            return int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top)
    except Exception:
        pass
    return 0, 0, 1920, 1080
