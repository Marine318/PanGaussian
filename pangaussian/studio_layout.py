"""Visual styling and viewport layout for the Dear PyGui desktop editor."""

from pathlib import Path

import dearpygui.dearpygui as dpg

ACCENT = (112, 217, 195)
MUTED = (160, 179, 195)
TEXT = (229, 237, 243)
SIDEBAR = 328


def install_style():
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            for slot, color in (
                (dpg.mvThemeCol_Text, TEXT),
                (dpg.mvThemeCol_TextDisabled, (115, 132, 148)),
                (dpg.mvThemeCol_WindowBg, (22, 30, 39)),
                (dpg.mvThemeCol_PopupBg, (28, 39, 49)),
                (dpg.mvThemeCol_TitleBgActive, (35, 54, 65)),
                (dpg.mvThemeCol_FrameBg, (41, 54, 68)),
                (dpg.mvThemeCol_FrameBgHovered, (53, 73, 87)),
                (dpg.mvThemeCol_FrameBgActive, (54, 84, 93)),
                (dpg.mvThemeCol_Button, (43, 59, 73)),
                (dpg.mvThemeCol_ButtonHovered, (55, 83, 94)),
                (dpg.mvThemeCol_ButtonActive, (44, 98, 96)),
                (dpg.mvThemeCol_Header, (36, 52, 65)),
                (dpg.mvThemeCol_HeaderHovered, (48, 71, 83)),
                (dpg.mvThemeCol_HeaderActive, (47, 85, 90)),
                (dpg.mvThemeCol_CheckMark, ACCENT),
                (dpg.mvThemeCol_SliderGrab, (94, 182, 168)),
                (dpg.mvThemeCol_SliderGrabActive, ACCENT),
                (dpg.mvThemeCol_Separator, (52, 68, 80)),
                (dpg.mvThemeCol_Border, (47, 62, 76)),
            ):
                dpg.add_theme_color(slot, color)
            for slot, args in (
                (dpg.mvStyleVar_WindowPadding, (14, 12)),
                (dpg.mvStyleVar_FramePadding, (8, 5)),
                (dpg.mvStyleVar_ItemSpacing, (7, 5)),
                (dpg.mvStyleVar_FrameRounding, (4,)),
                (dpg.mvStyleVar_GrabRounding, (4,)),
                (dpg.mvStyleVar_ScrollbarSize, (9,)),
            ):
                dpg.add_theme_style(slot, *args)
    dpg.bind_theme(theme)
    with dpg.theme() as primary:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (57, 139, 126))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (66, 156, 142))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (48, 119, 109))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
    dpg.bind_item_theme("_save_scene", primary)
    with dpg.theme() as canvas:
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (13, 20, 28))
    dpg.bind_item_theme("_primary_window", canvas)

    fonts = Path("/usr/share/fonts/truetype")
    for regular, bold in (
        ("inter/Inter-Regular.ttf", "inter/Inter-SemiBold.ttf"),
        (
            "liberation2/LiberationSans-Regular.ttf",
            "liberation2/LiberationSans-Bold.ttf",
        ),
        ("dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    ):
        if (fonts / regular).is_file() and (fonts / bold).is_file():
            with dpg.font_registry():
                body = dpg.add_font(str(fonts / regular), 16)
                heading = dpg.add_font(str(fonts / bold), 23)
            dpg.bind_font(body)
            for tag in ("_studio_title", "_inspector_title"):
                dpg.bind_item_font(tag, heading)
            break


def fit_viewport(width, height):
    """Fit the image into the canvas while keeping the native render resolution."""
    w = dpg.get_viewport_client_width()
    h = dpg.get_viewport_client_height()
    if w <= 0 or h <= 0:
        return
    canvas_width = w - SIDEBAR
    available_w = max(1, canvas_width - 32)
    available_h = max(1, h - 116)
    scale = min(available_w / width, available_h / height)
    iw, ih = max(1, round(width * scale)), max(1, round(height * scale))
    dpg.configure_item(
        "_scene_image",
        width=iw,
        height=ih,
        pos=((canvas_width - iw) // 2, 63 + (available_h - ih) // 2),
    )
    dpg.configure_item("_canvas_footer", pos=(16, h - 39))
    dpg.configure_item(
        "_control_window", pos=(canvas_width, 0), width=SIDEBAR, height=h
    )


def texture_pixel(mouse, origin, extent, width, height):
    x, y = mouse[0] - origin[0], mouse[1] - origin[1]
    w, h = extent
    if w > 0 and h > 0 and 0 <= x < w and 0 <= y < h:
        return int(x * width / w), int(y * height / h)
    return None
