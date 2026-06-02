from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from .visualization import make_error_map_pcd, print_sample, require_open3d, side_by_side_point_clouds


GEOMETRY_NAMES = ("GT", "Pred", "Error")


def run_app(initial_dir: str | Path | None = None) -> None:
    o3d = require_open3d()
    try:
        import open3d.visualization.gui as gui
        from open3d.visualization import rendering
    except ImportError:
        print("Open3D GUI support is not available in this installation.", file=sys.stderr)
        return

    app = gui.Application.instance
    app.initialize()

    window = app.create_window("Open3DML Dataset Viewer", 1600, 900)
    scene = gui.SceneWidget()
    scene.scene = rendering.Open3DScene(window.renderer)
    scene.scene.set_background(np.array([0.05, 0.05, 0.05, 1.0], dtype=np.float32))
    scene.scene.show_axes(True)

    em = window.theme.font_size
    panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    panel.preferred_width = 22 * em

    path_label = gui.Label("No dataset selected")
    status_label = gui.Label("Open a folder containing .ply files (paired *_gt/*_pred or any .ply).")
    count_label = gui.Label("0 samples")
    open_button = gui.Button("Open Dataset")
    reload_button = gui.Button("Reload")
    previous_button = gui.Button("Previous")
    next_button = gui.Button("Next")
    reset_camera_button = gui.Button("Reset Camera")

    sample_list = gui.ListView()
    sample_list.set_max_visible_items(-1)

    percentile_label = gui.Label("Error percentile: 95")
    percentile_slider = gui.Slider(gui.Slider.DOUBLE)
    percentile_slider.set_limits(50.0, 100.0)
    percentile_slider.double_value = 95.0

    point_size_label = gui.Label("Point size: 3")
    point_size_slider = gui.Slider(gui.Slider.INT)
    point_size_slider.set_limits(1, 12)
    point_size_slider.int_value = 3

    show_axes = gui.Checkbox("Axes")
    show_axes.checked = True
    show_ground = gui.Checkbox("Ground")
    show_ground.checked = False
    show_skybox = gui.Checkbox("Skybox")
    show_skybox.checked = False
    show_labels = gui.Checkbox("Labels")
    show_labels.checked = True

    background_select = gui.Combobox()
    background_select.add_item("Dark")
    background_select.add_item("Light")
    background_select.add_item("Blue")
    background_select.selected_index = 0

    shader_select = gui.Combobox()
    shader_select.add_item("Unlit")
    shader_select.add_item("Lit")
    shader_select.selected_index = 0

    lighting_select = gui.Combobox()
    lighting_select.add_item("No Shadows")
    lighting_select.add_item("Medium Shadows")
    lighting_select.add_item("Soft Shadows")
    lighting_select.selected_index = 0

    ground_select = gui.Combobox()
    ground_select.add_item("XZ")
    ground_select.add_item("XY")
    ground_select.add_item("YZ")
    ground_select.selected_index = 0

    controls_select = gui.Combobox()
    controls_select.add_item("Orbit")
    controls_select.add_item("Trackball")
    controls_select.add_item("Fly")
    controls_select.add_item("Rotate Model")
    controls_select.selected_index = 0

    show_gt = gui.Checkbox("GT")
    show_pred = gui.Checkbox("Pred")
    show_error = gui.Checkbox("Error")
    for checkbox in (show_gt, show_pred, show_error):
        checkbox.checked = True

    button_row = gui.Horiz(0.5 * em)
    button_row.add_child(open_button)
    button_row.add_child(reload_button)

    nav_row = gui.Horiz(0.5 * em)
    nav_row.add_child(previous_button)
    nav_row.add_child(next_button)
    nav_row.add_child(reset_camera_button)

    visibility_row = gui.Horiz(0.5 * em)
    visibility_row.add_child(show_gt)
    visibility_row.add_child(show_pred)
    visibility_row.add_child(show_error)

    scene_toggle_row = gui.Horiz(0.5 * em)
    scene_toggle_row.add_child(show_axes)
    scene_toggle_row.add_child(show_ground)
    scene_toggle_row.add_child(show_skybox)
    scene_toggle_row.add_child(show_labels)

    render_settings = gui.CollapsableVert("Render Settings", 0.5 * em, gui.Margins(0, 0, 0, 0))
    render_settings.add_child(point_size_label)
    render_settings.add_child(point_size_slider)
    render_settings.add_child(gui.Label("Shader"))
    render_settings.add_child(shader_select)
    render_settings.add_child(gui.Label("Lighting"))
    render_settings.add_child(lighting_select)
    render_settings.add_child(gui.Label("Background"))
    render_settings.add_child(background_select)
    render_settings.add_child(gui.Label("Ground Plane"))
    render_settings.add_child(ground_select)
    render_settings.add_child(scene_toggle_row)
    render_settings.add_child(gui.Label("Mouse Controls"))
    render_settings.add_child(controls_select)
    render_settings.add_child(visibility_row)

    panel.add_child(button_row)
    panel.add_child(path_label)
    panel.add_child(count_label)
    panel.add_child(sample_list)
    panel.add_child(nav_row)
    panel.add_child(percentile_label)
    panel.add_child(percentile_slider)
    panel.add_child(render_settings)
    panel.add_child(status_label)

    window.add_child(scene)
    window.add_child(panel)

    state = {
        "directory": None,
        "mode": "none",
        "pairs": [],
        "files": [],
        "stems": [],
        "geometry_names": (),
        "index": -1,
        "labels": [],
        "material": _point_material(rendering, 3.0),
        "bounds": None,
        "label_data": [],
        "show_labels": True,
    }

    def layout(_ctx) -> None:
        rect = window.content_rect
        panel_width = int(24 * em)
        panel.frame = gui.Rect(rect.x, rect.y, panel_width, rect.height)
        scene.frame = gui.Rect(rect.x + panel_width, rect.y, rect.width - panel_width, rect.height)

    def set_status(text: str) -> None:
        status_label.text = text
        window.post_redraw()

    def refresh_visibility() -> None:
        checkboxes = (show_gt, show_pred, show_error)
        for name, checkbox in zip(state["geometry_names"], checkboxes):
            if scene.scene.has_geometry(name):
                scene.scene.show_geometry(name, checkbox.checked)
        scene.force_redraw()

    def set_pair_visibility_ui(enabled: bool) -> None:
        show_pred.enabled = enabled
        show_error.enabled = enabled
        if not enabled:
            show_pred.checked = False
            show_error.checked = False

    def update_axes(checked: bool) -> None:
        scene.scene.show_axes(checked)
        scene.force_redraw()

    def update_ground(_checked: bool) -> None:
        planes = (rendering.Scene.XZ, rendering.Scene.XY, rendering.Scene.YZ)
        scene.scene.show_ground_plane(show_ground.checked, planes[ground_select.selected_index])
        scene.force_redraw()

    def update_skybox(checked: bool) -> None:
        scene.scene.show_skybox(checked)
        scene.force_redraw()

    def refresh_labels() -> None:
        for label in state["labels"]:
            scene.remove_3d_label(label)
        state["labels"] = []
        if not state["show_labels"]:
            scene.force_redraw()
            return
        for position, text in state["label_data"]:
            state["labels"].append(scene.add_3d_label(position, text))
        scene.force_redraw()

    def update_labels(checked: bool) -> None:
        state["show_labels"] = checked
        refresh_labels()

    def update_background(_text: str, index: int) -> None:
        colors = (
            np.array([0.05, 0.05, 0.05, 1.0], dtype=np.float32),
            np.array([0.92, 0.92, 0.9, 1.0], dtype=np.float32),
            np.array([0.03, 0.07, 0.13, 1.0], dtype=np.float32),
        )
        scene.scene.set_background(colors[index])
        scene.force_redraw()

    def update_shader(_text: str, index: int) -> None:
        shaders = ("defaultUnlit", "defaultLit")
        state["material"].shader = shaders[index]
        update_scene_material()

    def update_lighting(_text: str, index: int) -> None:
        profiles = (
            rendering.Open3DScene.NO_SHADOWS,
            rendering.Open3DScene.MED_SHADOWS,
            rendering.Open3DScene.SOFT_SHADOWS,
        )
        scene.scene.set_lighting(profiles[index], np.array([0.577, -0.577, -0.577], dtype=np.float32))
        scene.force_redraw()

    def update_controls(_text: str, index: int) -> None:
        controls = (
            gui.SceneWidget.ROTATE_CAMERA,
            gui.SceneWidget.ROTATE_CAMERA_SPHERE,
            gui.SceneWidget.FLY,
            gui.SceneWidget.ROTATE_MODEL,
        )
        scene.set_view_controls(controls[index])
        scene.force_redraw()

    def update_scene_material() -> None:
        if state["index"] >= 0:
            scene.scene.update_material(state["material"])
            scene.force_redraw()

    def reset_camera() -> None:
        if state["bounds"] is not None:
            scene.setup_camera(60.0, state["bounds"], state["bounds"].get_center())
            scene.force_redraw()

    def load_sample(index: int, *, reset_camera: bool = False) -> None:
        if state["mode"] == "pair":
            if not state["pairs"]:
                return
            state["index"] = index % len(state["pairs"])
            sample_list.selected_index = state["index"]
            gt_path, pred_path = state["pairs"][state["index"]]

            gt = o3d.io.read_point_cloud(str(gt_path))
            pred = o3d.io.read_point_cloud(str(pred_path))
            error_pcd, errors = make_error_map_pcd(gt, pred, o3d, percentile=percentile_slider.double_value)
            if error_pcd is None or errors is None:
                set_status(f"Cannot render {gt_path.stem}: point counts do not match.")
                return

            print_sample(
                state["index"],
                len(state["pairs"]),
                str(gt_path),
                str(pred_path),
                errors,
                percentile_slider.double_value,
            )
            render_sample(o3d, scene, state, (gt, pred, error_pcd), GEOMETRY_NAMES, state["stems"][state["index"]], reset_camera)
            refresh_visibility()
            set_status(
                f"{state['stems'][state['index']]} | mean {errors.mean():.4f}m | "
                f"median {np.median(errors):.4f}m | max {errors.max():.4f}m"
            )
            return

        if state["mode"] == "single":
            if not state["files"]:
                return
            state["index"] = index % len(state["files"])
            sample_list.selected_index = state["index"]
            path = state["files"][state["index"]]
            pcd = o3d.io.read_point_cloud(str(path))
            if pcd.is_empty():
                set_status(f"Empty or invalid point cloud: {path.name}")
                return
            render_sample(o3d, scene, state, (pcd,), ("Cloud",), path.stem, reset_camera)
            refresh_visibility()
            set_status(f"{path.name} | {len(pcd.points)} points")
            return

    def open_directory(directory: str | Path) -> None:
        source = Path(directory)
        mode, samples, stems = discover_pointcloud_samples(source)
        state["directory"] = source
        state["mode"] = mode
        state["pairs"] = samples if mode == "pair" else []
        state["files"] = samples if mode == "single" else []
        state["stems"] = stems
        state["geometry_names"] = GEOMETRY_NAMES if mode == "pair" else ("Cloud",)
        path_label.text = str(source)
        count_label.text = f"{len(stems)} samples"
        sample_list.set_items(state["stems"])
        state["index"] = 0 if stems else -1
        set_pair_visibility_ui(mode == "pair")
        percentile_slider.enabled = mode == "pair"
        if not stems:
            scene.scene.clear_geometry()
            set_status("No .ply files found in this folder.")
            return
        if mode == "pair":
            set_status("GT / Pred / Error mode")
        else:
            set_status("Single .ply mode — use list or Previous/Next to browse")
        load_sample(0, reset_camera=True)

    def show_open_dialog() -> None:
        dialog = gui.FileDialog(gui.FileDialog.OPEN_DIR, "Open Dataset Folder", window.theme)
        if state["directory"] is not None:
            dialog.set_path(str(state["directory"]))
        dialog.set_on_cancel(window.close_dialog)

        def done(path: str) -> None:
            window.close_dialog()
            open_directory(path)

        dialog.set_on_done(done)
        window.show_dialog(dialog)

    def reload_current() -> None:
        if state["directory"] is not None:
            open_directory(state["directory"])

    def select_sample(_value: str, _is_double_click: bool) -> None:
        if sample_list.selected_index >= 0:
            load_sample(sample_list.selected_index, reset_camera=True)

    def previous_sample() -> None:
        load_sample(state["index"] - 1, reset_camera=False)

    def next_sample() -> None:
        load_sample(state["index"] + 1, reset_camera=False)

    def update_percentile(value: float) -> None:
        percentile_label.text = f"Error percentile: {value:.0f}"
        if state["index"] >= 0:
            load_sample(state["index"], reset_camera=False)

    def update_point_size(value: float) -> None:
        value = int(value)
        point_size_label.text = f"Point size: {value}"
        state["material"].point_size = float(value)
        update_scene_material()

    open_button.set_on_clicked(show_open_dialog)
    reload_button.set_on_clicked(reload_current)
    previous_button.set_on_clicked(previous_sample)
    next_button.set_on_clicked(next_sample)
    reset_camera_button.set_on_clicked(reset_camera)
    sample_list.set_on_selection_changed(select_sample)
    percentile_slider.set_on_value_changed(update_percentile)
    point_size_slider.set_on_value_changed(update_point_size)
    show_axes.set_on_checked(update_axes)
    show_ground.set_on_checked(update_ground)
    show_skybox.set_on_checked(update_skybox)
    show_labels.set_on_checked(update_labels)
    background_select.set_on_selection_changed(update_background)
    shader_select.set_on_selection_changed(update_shader)
    lighting_select.set_on_selection_changed(update_lighting)
    ground_select.set_on_selection_changed(lambda _text, _index: update_ground(show_ground.checked))
    controls_select.set_on_selection_changed(update_controls)
    show_gt.set_on_checked(lambda _checked: refresh_visibility())
    show_pred.set_on_checked(lambda _checked: refresh_visibility())
    show_error.set_on_checked(lambda _checked: refresh_visibility())
    window.set_on_layout(layout)

    if initial_dir is not None:
        open_directory(initial_dir)

    app.run()


def discover_pointcloud_pairs(directory: Path) -> list[tuple[Path, Path]]:
    gt_by_stem = {file.name.removesuffix("_gt.ply"): file for file in directory.glob("*_gt.ply")}
    pred_by_stem = {file.name.removesuffix("_pred.ply"): file for file in directory.glob("*_pred.ply")}
    stems = sorted(set(gt_by_stem) & set(pred_by_stem), key=natural_sort_key)
    return [(gt_by_stem[stem], pred_by_stem[stem]) for stem in stems]


def discover_pointcloud_samples(directory: Path) -> tuple[str, list, list[str]]:
    pairs = discover_pointcloud_pairs(directory)
    if pairs:
        stems = [gt.name.removesuffix("_gt.ply") for gt, _pred in pairs]
        return "pair", pairs, stems
    files = sorted(directory.glob("*.ply"), key=lambda path: natural_sort_key(path.name))
    if files:
        return "single", files, [path.stem for path in files]
    return "none", [], []


def render_sample(
    o3d,
    scene_widget,
    state: dict,
    pcds,
    geometry_names: tuple[str, ...],
    stem: str,
    reset_camera: bool,
) -> None:
    for label in state["labels"]:
        scene_widget.remove_3d_label(label)
    state["labels"] = []
    state["label_data"] = []
    scene_widget.scene.clear_geometry()

    positioned = pcds if len(pcds) == 1 else side_by_side_point_clouds(o3d, pcds)
    for name, pcd in zip(geometry_names, positioned):
        scene_widget.scene.add_geometry(name, pcd, state["material"])
        center = np.asarray(pcd.get_axis_aligned_bounding_box().get_center(), dtype=np.float32)
        state["label_data"].append((center, f"{name} - {stem}"))
        if state["show_labels"]:
            state["labels"].append(scene_widget.add_3d_label(center, f"{name} - {stem}"))

    bounds = combined_bounds(o3d, positioned)
    state["bounds"] = bounds
    if reset_camera:
        scene_widget.setup_camera(60.0, bounds, bounds.get_center())
    scene_widget.force_redraw()


def combined_bounds(o3d, pcds):
    mins = np.vstack([pcd.get_axis_aligned_bounding_box().get_min_bound() for pcd in pcds])
    maxs = np.vstack([pcd.get_axis_aligned_bounding_box().get_max_bound() for pcd in pcds])
    return o3d.geometry.AxisAlignedBoundingBox(mins.min(axis=0), maxs.max(axis=0))


def natural_sort_key(value: str):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def _point_material(rendering, point_size: float):
    material = rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = point_size
    return material
