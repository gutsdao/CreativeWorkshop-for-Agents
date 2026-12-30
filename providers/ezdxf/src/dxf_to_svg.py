"""Convert a DXF CAD or laser-cutting drawing into a layered, real-size SVG."""
import math
import os
import re
import xml.etree.ElementTree as ET

import ezdxf
from ezdxf import colors as dxf_colors
from ezdxf import path as ezpath
from ezdxf import units as dxf_units

SVG_NS = "http://www.w3.org/2000/svg"
MAX_INSERT_DEPTH = 16

# Scale factor from DXF $INSUNITS code to millimetres.
INSUNITS_TO_MM = {
    dxf_units.IN: 25.4,
    dxf_units.FT: 304.8,
    dxf_units.MI: 1_609_344.0,
    dxf_units.MM: 1.0,
    dxf_units.CM: 10.0,
    dxf_units.M: 1000.0,
    dxf_units.KM: 1_000_000.0,
    8: 0.0000254,  # microinches
    9: 0.0254,  # mils
    dxf_units.YD: 914.4,
    12: 1e-6,  # nanometres
    13: 0.001,  # micrometres
    dxf_units.DM: 100.0,
    15: 10_000.0,  # decametres
    16: 100_000.0,  # hectometres
}

INSUNITS_NAME = {
    dxf_units.IN: "inch",
    dxf_units.FT: "foot",
    dxf_units.MI: "mile",
    dxf_units.MM: "mm",
    dxf_units.CM: "cm",
    dxf_units.M: "m",
    dxf_units.KM: "km",
    9: "mil",
    dxf_units.YD: "yard",
    13: "um",
    dxf_units.DM: "dm",
}

DEFAULT_UNIT_MM = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "inch": 25.4,
    "foot": 304.8,
}

# Conversion from millimetres to the chosen SVG output unit.
MM_TO_OUTPUT = {
    "mm": (1.0, "mm"),
    "inch": (1.0 / 25.4, "in"),
    "px": (96.0 / 25.4, "px"),
}

LINETYPE_DASHES = {
    "DASHED": (4.0, 2.0),
    "DASHED2": (2.0, 1.0),
    "DASHEDX2": (8.0, 4.0),
    "HIDDEN": (2.5, 1.5),
    "HIDDEN2": (1.25, 0.75),
    "DOT": (0.5, 1.5),
    "DOT2": (0.25, 0.75),
    "CENTER": (6.0, 1.5, 1.5, 1.5),
    "DASHDOT": (4.0, 1.5, 0.5, 1.5),
    "PHANTOM": (6.0, 1.5, 1.5, 1.5, 1.5, 1.5),
}


def _fmt(value, precision):
    text = f"{value:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _safe_id(name, used):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", name.strip()).strip("-") or "layer"
    if not cleaned[0].isalpha() and cleaned[0] != "_":
        cleaned = f"layer-{cleaned}"
    candidate, n = cleaned, 1
    while candidate.lower() in used:
        n += 1
        candidate = f"{cleaned}-{n}"
    used.add(candidate.lower())
    return candidate


def _resolve_units(doc, default_unit, warnings):
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    if code in INSUNITS_TO_MM:
        return INSUNITS_TO_MM[code], INSUNITS_NAME.get(code, f"insunits-{code}")
    fallback = DEFAULT_UNIT_MM.get(default_unit, 1.0)
    if code == 0:
        warnings.append(f"DXF has no $INSUNITS set; assumed {default_unit}")
    else:
        warnings.append(f"Unrecognised DXF $INSUNITS code {code}; assumed {default_unit}")
    return fallback, default_unit


def _layer_visible(doc, layer_name):
    if layer_name not in doc.layers:
        return True
    layer = doc.layers.get(layer_name)
    return not (layer.is_off() or layer.is_frozen())


def _aci_to_hex(aci, background):
    if aci == 7:
        return "#ffffff" if background == "black" else "#000000"
    if 1 <= aci <= 255:
        r, g, b = dxf_colors.aci2rgb(aci)
        return f"#{r:02x}{g:02x}{b:02x}"
    return "#ffffff" if background == "black" else "#000000"


def _resolve_color(doc, entity, layer_name, parent_color, background):
    if entity.dxf.hasattr("true_color"):
        rgb = dxf_colors.int2rgb(int(entity.dxf.true_color))
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    aci = int(entity.dxf.get("color", dxf_colors.BYLAYER))
    if aci == dxf_colors.BYBLOCK:
        if parent_color:
            return parent_color
        return "#ffffff" if background == "black" else "#000000"
    if aci == dxf_colors.BYLAYER:
        if layer_name in doc.layers:
            layer = doc.layers.get(layer_name)
            if layer.dxf.hasattr("true_color"):
                rgb = dxf_colors.int2rgb(int(layer.dxf.true_color))
                return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            return _aci_to_hex(abs(int(layer.color)), background)
        return "#ffffff" if background == "black" else "#000000"
    return _aci_to_hex(abs(aci), background)


def _resolve_stroke_mm(doc, entity, layer_name, default_stroke_mm, uniform_stroke):
    if uniform_stroke:
        return default_stroke_mm
    lw = int(entity.dxf.get("lineweight", -1))
    if lw == -1 and layer_name in doc.layers:
        lw = int(doc.layers.get(layer_name).dxf.get("lineweight", -3))
    if lw > 0:
        return max(0.05, lw / 100.0)
    return default_stroke_mm


def _resolve_dasharray(doc, entity, layer_name, stroke_out):
    lt = str(entity.dxf.get("linetype", "BYLAYER") or "BYLAYER").upper()
    if lt == "BYLAYER" and layer_name in doc.layers:
        lt = str(doc.layers.get(layer_name).dxf.get("linetype", "CONTINUOUS") or "CONTINUOUS").upper()
    pattern = LINETYPE_DASHES.get(lt)
    if not pattern:
        return None
    scale = max(stroke_out, 0.25)
    return [round(v * scale * 2.0, 3) for v in pattern]


def _collect_entities(doc, entities, include_hidden, parent_layer=None, parent_color=None,
                      background="transparent", depth=0, warnings=None):
    items = []
    for entity in entities:
        dxftype = entity.dxftype()
        raw_layer = str(entity.dxf.get("layer", "0") or "0")
        layer_name = parent_layer if (raw_layer == "0" and parent_layer) else raw_layer
        if not include_hidden and not _layer_visible(doc, layer_name):
            continue
        color = _resolve_color(doc, entity, layer_name, parent_color, background)
        if dxftype == "INSERT":
            if depth >= MAX_INSERT_DEPTH:
                if warnings is not None:
                    warnings.append(f"Skipped deeply nested block reference {entity.dxf.get('name', '')!r}")
                continue
            try:
                virtual = list(entity.virtual_entities())
            except Exception:
                if warnings is not None:
                    warnings.append(f"Could not expand block reference {entity.dxf.get('name', '')!r}")
                continue
            items.extend(
                _collect_entities(
                    doc,
                    virtual,
                    include_hidden,
                    parent_layer=layer_name,
                    parent_color=color,
                    background=background,
                    depth=depth + 1,
                    warnings=warnings,
                )
            )
            continue
        items.append((entity, layer_name, color))
    return items


def _path_points_for_bounds(path_obj):
    pts = []
    start = path_obj.start
    pts.append((float(start.x), float(start.y)))
    for cmd in path_obj.commands():
        if cmd.type == ezpath.Command.LINE_TO:
            pts.append((float(cmd.end.x), float(cmd.end.y)))
        elif cmd.type == ezpath.Command.CURVE3_TO:
            pts.append((float(cmd.ctrl.x), float(cmd.ctrl.y)))
            pts.append((float(cmd.end.x), float(cmd.end.y)))
        elif cmd.type == ezpath.Command.CURVE4_TO:
            pts.append((float(cmd.ctrl1.x), float(cmd.ctrl1.y)))
            pts.append((float(cmd.ctrl2.x), float(cmd.ctrl2.y)))
            pts.append((float(cmd.end.x), float(cmd.end.y)))
        elif cmd.type == ezpath.Command.MOVE_TO:
            pts.append((float(cmd.end.x), float(cmd.end.y)))
    return pts


def _extract_primitives(doc, collected, include_text, default_stroke_mm, uniform_stroke,
                        unit_to_out, mm_to_out, warnings):
    primitives = []
    skipped_types = {}

    for entity, layer_name, color in collected:
        dxftype = entity.dxftype()
        stroke_mm = _resolve_stroke_mm(doc, entity, layer_name, default_stroke_mm, uniform_stroke)
        stroke_out = stroke_mm * mm_to_out
        dashes = _resolve_dasharray(doc, entity, layer_name, stroke_out)

        if dxftype == "LINE":
            s, e = entity.dxf.start, entity.dxf.end
            p1 = (float(s.x) * unit_to_out, float(s.y) * unit_to_out)
            p2 = (float(e.x) * unit_to_out, float(e.y) * unit_to_out)
            primitives.append({
                "kind": "line", "layer": layer_name, "color": color,
                "stroke": stroke_out, "dashes": dashes, "p1": p1, "p2": p2,
                "bounds": [p1, p2],
            })
        elif dxftype == "CIRCLE":
            c = entity.dxf.center
            cx, cy = float(c.x) * unit_to_out, float(c.y) * unit_to_out
            r = abs(float(entity.dxf.radius)) * unit_to_out
            if r <= 0:
                continue
            primitives.append({
                "kind": "circle", "layer": layer_name, "color": color,
                "stroke": stroke_out, "dashes": dashes, "cx": cx, "cy": cy, "r": r,
                "bounds": [(cx - r, cy - r), (cx + r, cy + r)],
            })
        elif dxftype in ("ARC", "LWPOLYLINE", "POLYLINE", "SPLINE", "ELLIPSE"):
            try:
                path_obj = ezpath.make_path(entity)
            except Exception:
                skipped_types[dxftype] = skipped_types.get(dxftype, 0) + 1
                continue
            pts = _path_points_for_bounds(path_obj)
            if not pts:
                continue
            scaled_bounds = [(x * unit_to_out, y * unit_to_out) for x, y in pts]
            primitives.append({
                "kind": "path", "layer": layer_name, "color": color,
                "stroke": stroke_out, "dashes": dashes, "fill": None,
                "paths": [path_obj], "bounds": scaled_bounds,
            })
        elif dxftype == "HATCH":
            try:
                hatch_paths = list(ezpath.from_hatch(entity))
            except Exception:
                skipped_types[dxftype] = skipped_types.get(dxftype, 0) + 1
                continue
            pts = []
            for hp in hatch_paths:
                pts.extend(_path_points_for_bounds(hp))
            if not pts:
                continue
            scaled_bounds = [(x * unit_to_out, y * unit_to_out) for x, y in pts]
            primitives.append({
                "kind": "path", "layer": layer_name, "color": color,
                "stroke": 0.0, "dashes": None, "fill": color,
                "paths": hatch_paths, "bounds": scaled_bounds,
            })
        elif dxftype in ("SOLID", "TRACE", "3DFACE"):
            verts = entity.wcs_vertices()
            if len(verts) < 3:
                continue
            # DXF SOLID/TRACE stores vertices in bowtie order (0, 1, 3, 2) for quads.
            if dxftype in ("SOLID", "TRACE") and len(verts) == 4:
                verts = [verts[0], verts[1], verts[3], verts[2]]
            pts = [(float(v.x) * unit_to_out, float(v.y) * unit_to_out) for v in verts]
            primitives.append({
                "kind": "polygon", "layer": layer_name, "color": color,
                "stroke": 0.0, "dashes": None, "fill": color,
                "points": pts, "bounds": pts,
            })
        elif dxftype == "POINT":
            loc = entity.dxf.location
            cx, cy = float(loc.x) * unit_to_out, float(loc.y) * unit_to_out
            r = max(stroke_out, 0.25 * mm_to_out)
            primitives.append({
                "kind": "dot", "layer": layer_name, "color": color,
                "cx": cx, "cy": cy, "r": r,
                "bounds": [(cx - r, cy - r), (cx + r, cy + r)],
            })
        elif dxftype in ("TEXT", "MTEXT"):
            if not include_text:
                continue
            if dxftype == "TEXT":
                content = str(entity.dxf.get("text", "") or "").strip()
                ins = entity.dxf.insert
                height = abs(float(entity.dxf.get("height", 2.5))) * unit_to_out
                rotation = float(entity.dxf.get("rotation", 0.0))
                halign = int(entity.dxf.get("halign", 0))
                anchor = "middle" if halign == 1 else ("end" if halign == 2 else "start")
            else:
                content = entity.plain_text().strip()
                ins = entity.dxf.insert
                height = abs(float(entity.dxf.get("char_height", 2.5))) * unit_to_out
                rotation = float(entity.dxf.get("rotation", 0.0))
                attach = int(entity.dxf.get("attachment_point", 1))
                anchor = "middle" if attach in (2, 5, 8) else ("end" if attach in (3, 6, 9) else "start")
            if not content:
                continue
            tx, ty = float(ins.x) * unit_to_out, float(ins.y) * unit_to_out
            font_size = max(height, 1.0 * mm_to_out)
            est_w = max(font_size * 0.6 * max(len(line) for line in content.splitlines()), font_size)
            est_h = font_size * max(1, len(content.splitlines()))
            primitives.append({
                "kind": "text", "layer": layer_name, "color": color,
                "x": tx, "y": ty, "font_size": font_size, "rotation": rotation,
                "anchor": anchor, "lines": content.splitlines(),
                "bounds": [(tx, ty - est_h), (tx + est_w, ty + est_h)],
            })
        else:
            skipped_types[dxftype] = skipped_types.get(dxftype, 0) + 1

    for dtype, count in sorted(skipped_types.items()):
        warnings.append(f"Skipped {count} unsupported {dtype} {'entity' if count == 1 else 'entities'}")
    return primitives, sum(skipped_types.values())


def _path_to_svg_d(path_obj, unit_to_out, min_x, max_y, pad, precision):
    def tx(x):
        return _fmt(float(x) * unit_to_out - min_x + pad, precision)

    def ty(y):
        return _fmt(max_y - float(y) * unit_to_out + pad, precision)

    parts = [f"M {tx(path_obj.start.x)} {ty(path_obj.start.y)}"]
    for cmd in path_obj.commands():
        if cmd.type == ezpath.Command.MOVE_TO:
            parts.append(f"M {tx(cmd.end.x)} {ty(cmd.end.y)}")
        elif cmd.type == ezpath.Command.LINE_TO:
            parts.append(f"L {tx(cmd.end.x)} {ty(cmd.end.y)}")
        elif cmd.type == ezpath.Command.CURVE3_TO:
            parts.append(f"Q {tx(cmd.ctrl.x)} {ty(cmd.ctrl.y)} {tx(cmd.end.x)} {ty(cmd.end.y)}")
        elif cmd.type == ezpath.Command.CURVE4_TO:
            parts.append(
                f"C {tx(cmd.ctrl1.x)} {ty(cmd.ctrl1.y)} "
                f"{tx(cmd.ctrl2.x)} {ty(cmd.ctrl2.y)} "
                f"{tx(cmd.end.x)} {ty(cmd.end.y)}"
            )
    if path_obj.is_closed:
        parts.append("Z")
    return " ".join(parts)


def convert(inp, settings, out_dir):
    if not os.path.isfile(inp):
        raise ValueError(f"DXF file not found: {inp}")
    try:
        doc = ezdxf.readfile(inp)
    except Exception as exc:
        raise ValueError(f"could not read DXF drawing: {exc}") from exc

    layers_mode = str(settings.get("layers", "preserve"))
    include_hidden = bool(settings.get("include_hidden", False))
    include_text = bool(settings.get("include_text", True))
    stroke_width_mm = float(settings.get("stroke_width", 0.25))
    uniform_stroke = bool(settings.get("uniform_stroke", False))
    padding_mm = float(settings.get("padding", 0.0))
    background = str(settings.get("background", "transparent"))
    out_unit = str(settings.get("units", "mm"))
    default_units = str(settings.get("default_units", "mm"))
    precision = int(settings.get("precision", 3))

    warnings = []
    source_to_mm, source_unit_name = _resolve_units(doc, default_units, warnings)
    mm_to_out, svg_unit_suffix = MM_TO_OUTPUT[out_unit]
    unit_to_out = source_to_mm * mm_to_out
    pad_out = padding_mm * mm_to_out

    msp = doc.modelspace()
    collected = _collect_entities(
        doc, msp, include_hidden, background=background, warnings=warnings
    )
    primitives, skipped_count = _extract_primitives(
        doc, collected, include_text, stroke_width_mm, uniform_stroke,
        unit_to_out, mm_to_out, warnings,
    )
    if not primitives:
        raise ValueError("this DXF drawing contains no visible 2D geometry to export")

    all_x = [pt[0] for prim in primitives for pt in prim["bounds"]]
    all_y = [pt[1] for prim in primitives for pt in prim["bounds"]]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    # Guard against degenerate zero-width or zero-height drawings (e.g. a single horizontal line).
    min_span = max(stroke_width_mm * mm_to_out * 2.0, 1e-3)
    raw_w = max(max_x - min_x, min_span)
    raw_h = max(max_y - min_y, min_span)
    total_w = raw_w + 2.0 * pad_out
    total_h = raw_h + 2.0 * pad_out

    def map_x(x):
        return x - min_x + pad_out

    def map_y(y):
        return max_y - y + pad_out

    ET.register_namespace("", SVG_NS)
    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "version": "1.1",
            "width": f"{_fmt(total_w, precision)}{svg_unit_suffix}",
            "height": f"{_fmt(total_h, precision)}{svg_unit_suffix}",
            "viewBox": f"0 0 {_fmt(total_w, precision)} {_fmt(total_h, precision)}",
        },
    )

    if background in ("white", "black"):
        ET.SubElement(
            svg,
            f"{{{SVG_NS}}}rect",
            {
                "x": "0",
                "y": "0",
                "width": _fmt(total_w, precision),
                "height": _fmt(total_h, precision),
                "fill": "#ffffff" if background == "white" else "#000000",
            },
        )

    # Preserve deterministic layer order: order of first appearance in the drawing.
    layer_order = []
    grouped = {}
    for prim in primitives:
        key = prim["layer"] if layers_mode == "preserve" else "drawing"
        if key not in grouped:
            layer_order.append(key)
            grouped[key] = []
        grouped[key].append(prim)

    used_ids = set()
    layer_summary = []
    for layer_name in layer_order:
        group_id = _safe_id(layer_name, used_ids)
        g_attrs = {"id": group_id}
        if layers_mode == "preserve":
            g_attrs["data-layer"] = layer_name
        group = ET.SubElement(svg, f"{{{SVG_NS}}}g", g_attrs)
        for prim in grouped[layer_name]:
            kind = prim["kind"]
            if kind == "line":
                attrs = {
                    "x1": _fmt(map_x(prim["p1"][0]), precision),
                    "y1": _fmt(map_y(prim["p1"][1]), precision),
                    "x2": _fmt(map_x(prim["p2"][0]), precision),
                    "y2": _fmt(map_y(prim["p2"][1]), precision),
                    "fill": "none",
                    "stroke": prim["color"],
                    "stroke-width": _fmt(prim["stroke"], precision),
                    "stroke-linecap": "round",
                }
                if prim["dashes"]:
                    attrs["stroke-dasharray"] = " ".join(_fmt(d, precision) for d in prim["dashes"])
                ET.SubElement(group, f"{{{SVG_NS}}}line", attrs)
            elif kind == "circle":
                attrs = {
                    "cx": _fmt(map_x(prim["cx"]), precision),
                    "cy": _fmt(map_y(prim["cy"]), precision),
                    "r": _fmt(prim["r"], precision),
                    "fill": "none",
                    "stroke": prim["color"],
                    "stroke-width": _fmt(prim["stroke"], precision),
                }
                if prim["dashes"]:
                    attrs["stroke-dasharray"] = " ".join(_fmt(d, precision) for d in prim["dashes"])
                ET.SubElement(group, f"{{{SVG_NS}}}circle", attrs)
            elif kind == "path":
                d_parts = [
                    _path_to_svg_d(p, unit_to_out, min_x, max_y, pad_out, precision)
                    for p in prim["paths"]
                ]
                attrs = {"d": " ".join(d_parts)}
                if prim["fill"]:
                    attrs["fill"] = prim["fill"]
                    attrs["fill-rule"] = "evenodd"
                    attrs["stroke"] = "none"
                else:
                    attrs["fill"] = "none"
                    attrs["stroke"] = prim["color"]
                    attrs["stroke-width"] = _fmt(prim["stroke"], precision)
                    attrs["stroke-linecap"] = "round"
                    attrs["stroke-linejoin"] = "round"
                    if prim["dashes"]:
                        attrs["stroke-dasharray"] = " ".join(_fmt(d, precision) for d in prim["dashes"])
                ET.SubElement(group, f"{{{SVG_NS}}}path", attrs)
            elif kind == "polygon":
                pts_str = " ".join(
                    f"{_fmt(map_x(x), precision)},{_fmt(map_y(y), precision)}"
                    for x, y in prim["points"]
                )
                ET.SubElement(
                    group,
                    f"{{{SVG_NS}}}polygon",
                    {"points": pts_str, "fill": prim["fill"], "stroke": "none"},
                )
            elif kind == "dot":
                ET.SubElement(
                    group,
                    f"{{{SVG_NS}}}circle",
                    {
                        "cx": _fmt(map_x(prim["cx"]), precision),
                        "cy": _fmt(map_y(prim["cy"]), precision),
                        "r": _fmt(prim["r"], precision),
                        "fill": prim["color"],
                        "stroke": "none",
                    },
                )
            elif kind == "text":
                tx_val = map_x(prim["x"])
                ty_val = map_y(prim["y"])
                attrs = {
                    "x": _fmt(tx_val, precision),
                    "y": _fmt(ty_val, precision),
                    "fill": prim["color"],
                    "font-family": "sans-serif",
                    "font-size": _fmt(prim["font_size"], precision),
                    "text-anchor": prim["anchor"],
                }
                if abs(prim["rotation"]) > 1e-4:
                    # DXF rotation is counter-clockwise (Y-up); SVG rotate is clockwise (Y-down).
                    attrs["transform"] = (
                        f"rotate({_fmt(-prim['rotation'], precision)} "
                        f"{_fmt(tx_val, precision)} {_fmt(ty_val, precision)})"
                    )
                text_el = ET.SubElement(group, f"{{{SVG_NS}}}text", attrs)
                lines = prim["lines"]
                if len(lines) == 1:
                    text_el.text = lines[0]
                else:
                    for idx, line_text in enumerate(lines):
                        tspan = ET.SubElement(
                            text_el,
                            f"{{{SVG_NS}}}tspan",
                            {
                                "x": _fmt(tx_val, precision),
                                "dy": "0" if idx == 0 else _fmt(prim["font_size"] * 1.2, precision),
                            },
                        )
                        tspan.text = line_text
        layer_summary.append({"name": layer_name, "id": group_id, "entities": len(grouped[layer_name])})

    ET.indent(svg, space="  ")
    out_path = os.path.join(out_dir, "drawing.svg")
    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="utf-8") + b"\n"
    with open(out_path, "wb") as f:
        f.write(xml_bytes)

    props = {
        "width": round(total_w, precision),
        "height": round(total_h, precision),
        "units": out_unit,
        "source_units": source_unit_name,
        "layers": layer_summary,
        "entity_count": len(primitives),
        "skipped_count": skipped_count,
        "format": "svg",
        "bytes": os.path.getsize(out_path),
    }
    if warnings:
        props["warnings"] = warnings
    return {"vector": {"path": out_path, "format": "svg", "props": props}}
