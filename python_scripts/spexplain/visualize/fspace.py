# Visualization fspace: shows the slice of an explanation in the 2D feature space through the sample (see slice),
# together with the diameter (see diam), the sample, and the decision regions of the classifier if given
# Only 2D slices are supported, assumes that the domains of the features are normalized to [0,1]
# Based on explviz/plot/panel.py of the branch explviz
# The samples are numbered from 1 as in the engine

import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, is_color_like, to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .. import Error
from ..dataset import default_class_name
from ..interpret import slice as slice_

# The default colors of the explanations, in order (from explviz/style.py), also referred to by their numbers from 1
COLORS = ('red', 'darkorange', 'green', 'blue', 'purple', 'cyan')
# The line styles of the explanations, referred to by their names or numbers from 1 (default: the first)
LINE_STYLES = ('solid', 'dashed', 'dotted', 'dashdot')
FILL_ALPHA = 0.1
# The outline of a region lies inside it, from its boundary inward: where it is close to an outline of a previous
# explanation (within OUTLINE_MAX_ANGLE degrees and OUTLINE_CLOSE outline widths), it is moved inward next to it,
# so that coinciding outlines stay visible as adjacent bands, and nearly coinciding ones look the same [pt]
LINE_WIDTH = 2.5
# The boundary of a region, besides its outline [pt]
BOUNDARY_WIDTH = 0.6
OUTLINE_CLOSE = 1.5
OUTLINE_MAX_ANGLE = 8
# The size of the markers of the explanations (hollow) [pt]
MARKER_SIZE = 7
# The length of the lines in the legend [font size], so that the line styles are recognizable
LEGEND_HANDLE_LENGTH = 3.5
SAMPLE_COLOR = 'black'
MARGIN = 0.05
TICKS_MIN_INTEGERS = 3
# The decision regions: light colors different from those of the explanations, cycled
CLASS_COLORS = ('navajowhite', 'lightskyblue', 'palegreen', 'thistle', 'lightgray', 'lightpink', 'paleturquoise',
                'wheat', 'lavender', 'peachpuff')
CLASS_ALPHA = 0.5
BOUNDARY_COLOR = 'black'
# The number of the points of the grid in each dimension
RESOLUTION = 300
# The region of a slice is a point if all its vertices are within this distance (in the scaled features)
POINT_TOLERANCE = 1e-9


class Config:
    """The configuration of the visualization given by its parameters."""

    def __init__(self, params, n_vars):
        self.var_indices = None
        # The domains of the features in the real units, otherwise normalized
        self.domains = None
        # The names of the features, or None
        self.names = None
        # The classifier for the decision regions, or None, and the names of the classes
        self.model = None
        self.class_names = None
        # Whether the sample is not shown
        self.exclude_sample = False
        # The colors, the line styles and the markers of the explanations (see styles)
        self.colors = None
        self.line_styles = None
        self.markers = None

        names = set()
        for param in params:
            name, *args = param.split()
            if name in names:
                raise Error(f'Duplicate parameter of fspace: {name}')
            names.add(name)
            if name == 'vars':
                self.var_indices = slice_.parse_vars(args, n_vars, 'fspace')
            else:
                raise Error(f'Unknown parameter of fspace: {param}')


def _parse_list(text, n, option, kind, values, is_valid):
    """The items of a list option: None for an empty item (the default), the value of a number from 1 (if values),
    otherwise the item itself if it is valid."""
    items = text.split(',')
    if len(items) > n:
        raise Error(f'Option {option} gives {len(items)} {kind}s for {n} explanations')
    parsed = []
    for item in (item.strip() for item in items):
        if not item:
            parsed.append(None)
        elif values and item.isdigit():
            i = int(item)
            if not 1 <= i <= len(values):
                raise Error(f'Option {option}: the number of a {kind} must be from 1 to {len(values)}: {item}')
            parsed.append(values[i - 1])
        elif is_valid(item):
            parsed.append(item)
        else:
            raise Error(f'Option {option}: unknown {kind}: {item}')
    return parsed + [None] * (n - len(parsed))


def _is_marker(marker):
    try:
        MarkerStyle(marker)
    except ValueError:
        return False
    return True


def styles(colors, line_styles, markers, n, warn):
    """The colors, the line styles and the markers of n explanations from the options --colors, --line-styles and
    --markers (or None).

    A color is a name or a code of matplotlib, or the number of a default color (COLORS) from 1; a line style is
    a name or a number from 1 (LINE_STYLES); a marker is a code of matplotlib, shown hollow at the vertices. An empty
    or missing item gets the default: the next default color not given to another explanation (all the default
    colors in order once they are all used, with a warning), the first line style, and no marker. The same color,
    line style or marker may be given more times, but not all of them to two explanations (a warning: they are not
    distinguishable).
    """
    colors = _parse_list(colors, n, '--colors', 'color', COLORS, is_color_like) if colors else [None] * n
    line_styles = _parse_list(line_styles, n, '--line-styles', 'line style', LINE_STYLES,
                              lambda style: style in LINE_STYLES) if line_styles else [None] * n

    used = {to_rgba(color) for color in colors if color}
    free = [color for color in COLORS if to_rgba(color) not in used]
    if colors.count(None) > len(free):
        warn(f'Not enough distinct colors for {n} explanations: the default colors are repeated')
        free += list(COLORS) * n
    free = iter(free)
    colors = [color or next(free) for color in colors]
    line_styles = [style or LINE_STYLES[0] for style in line_styles]
    markers = _parse_list(markers, n, '--markers', 'marker', (), _is_marker) if markers else [None] * n

    seen = {}
    for k, key in enumerate(zip(map(to_rgba, colors), line_styles, markers)):
        if key in seen:
            warn(f'Explanations {seen[key] + 1} and {k + 1} have the same color, line style and marker')
        seen.setdefault(key, k)
    return colors, line_styles, markers


def _axis_label(i, names):
    name = names[i] if names else None
    var = f'$x_{{{i + 1}}}$'
    return f'{name} ({var})' if name else var


def _draw_decision_regions(axes, sample, config):
    """The classes of the grid of points on the plane of the features through the sample."""
    a, b = config.var_indices
    grid = np.linspace(0, 1, RESOLUTION)
    xx, yy = np.meshgrid(grid, grid)
    X = np.tile(sample, (xx.size, 1))
    X[:, a], X[:, b] = xx.ravel(), yy.ravel()
    labels = config.model.classify(X).reshape(xx.shape)

    n_classes = config.model.n_classes()
    colors = [CLASS_COLORS[c % len(CLASS_COLORS)] for c in range(n_classes)]
    axes.imshow(labels, extent=(0, 1, 0, 1), origin='lower', interpolation='nearest', cmap=ListedColormap(colors),
                vmin=-0.5, vmax=n_classes - 0.5, alpha=CLASS_ALPHA, zorder=0)
    axes.contour(xx, yy, labels, levels=np.arange(n_classes - 1) + 0.5, colors=BOUNDARY_COLOR, linewidths=1.2,
                 zorder=0.5)

    names = config.class_names or [default_class_name(c) for c in range(n_classes)]
    return [Patch(facecolor=colors[c], alpha=CLASS_ALPHA, label=names[c]) for c in np.unique(labels)]


def _class_name(c, config):
    return config.class_names[c] if config.class_names else str(c)


def caption(idx, expected, sample, config):
    """The number of the sample and its computed class if the classifier is given, with the expected class if different,
    otherwise only the expected class."""
    if not config.model:
        return f'Sample {idx} (expected class: {_class_name(expected, config)})'
    computed = int(config.model.classify(sample[None, :])[0])
    title = f'Sample {idx} class {_class_name(computed, config)}'
    if computed != expected:
        title += f' (expected: {_class_name(expected, config)})'
    return title


def _is_point(vertices):
    """Whether the region of a slice (its vertices) is a single point, e.g. of an explanation that fixes both features."""
    return len(vertices) > 0 and np.ptp(np.asarray(vertices), axis=0).max() <= POINT_TOLERANCE


def _segment_distance(x, p, q):
    d = q - p
    t = np.clip(np.dot(x - p, d) / np.dot(d, d), 0, 1) if np.dot(d, d) > 0 else 0
    return np.linalg.norm(x - (p + t * d))


def _boundary_distance(x, vertices):
    """The distance of a point from the boundary of a convex region given by its vertices (counter-clockwise)."""
    if len(vertices) == 1:
        return np.linalg.norm(x - vertices[0])
    n = len(vertices)
    return min(_segment_distance(x, vertices[i], vertices[(i + 1) % n]) for i in range(n))


def _equal(vertices1, vertices2):
    """Whether two regions are equal: the vertices of each are on the boundary of the other (within POINT_TOLERANCE),
    also with collinear vertices."""
    return all(_boundary_distance(x, vertices2) <= POINT_TOLERANCE for x in vertices1) and \
        all(_boundary_distance(x, vertices1) <= POINT_TOLERANCE for x in vertices2)


def _corners(points):
    """The vertices of a convex polygon (counter-clockwise) without the collinear ones."""
    n = len(points)
    keep = []
    for i in range(n):
        p, q, r = points[i - 1], points[i], points[(i + 1) % n]
        u, v = q - p, r - q
        if abs(u[0] * v[1] - u[1] * v[0]) > 1e-9 * max(np.dot(u, u), np.dot(v, v), 1):
            keep.append(i)
    return points[keep]


def _edges(points):
    return [(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]


def _close(edge1, edge2, distance):
    """Whether two edges (of the boundaries of regions, counter-clockwise) are parallel, in the same direction,
    and within the distance."""
    (p, q), (r, s) = edge1, edge2
    u, v = (q - p) / np.linalg.norm(q - p), (s - r) / np.linalg.norm(s - r)
    if np.dot(u, v) < np.cos(np.radians(OUTLINE_MAX_ANGLE)):
        return False
    return min(_segment_distance((p + q) / 2, r, s), _segment_distance((r + s) / 2, p, q)) <= distance


def _inset(points, distances):
    """The polygon with the edges of a convex polygon (counter-clockwise) moved inward by the distances, or None if
    it does not fit inside."""
    lines = []
    for p, q in _edges(points):
        t = (q - p) / np.linalg.norm(q - p)
        lines.append((p, t))
    moved = [(p + d * np.array([-t[1], t[0]]), t) for (p, t), d in zip(lines, distances)]
    inset = []
    for (p1, t1), (p2, t2) in zip(moved[-1:] + moved[:-1], moved):
        s = np.linalg.solve(np.array([t1, -t2]).T, p2 - p1)[0]
        inset.append(p1 + s * t1)
    inset = np.array(inset)
    # Each edge keeps its direction, otherwise the region is too small for the outlines
    for (p, q), (r, s) in zip(_edges(points), _edges(inset)):
        if np.dot(q - p, s - r) <= 0:
            return None
    return inset


def _segment(points):
    """The endpoints of a segment given by its (collinear) points, directed to the right, or up."""
    p, q = max(((p, q) for p in points for q in points), key=lambda pq: np.linalg.norm(pq[1] - pq[0]))
    return np.array([p, q] if (q - p)[0] > 0 or (q - p)[0] == 0 and (q - p)[1] > 0 else [q, p])


def _outlines(regions, axes):
    """The outlines of the regions (their vertices, or None) in the data coordinates, as (kind, vertices), or None
    for a point or an empty region. Each outline lies on one side of its boundary, next to the close outlines of the
    previous regions on the same side (see LINE_WIDTH): of a polygon, the closed outline inside it; of a segment,
    the segment on the side with fewer of them."""
    to_display, to_data = axes.transData, axes.transData.inverted()
    width = LINE_WIDTH * axes.figure.dpi / 72
    # The edges of the previous outlines with their levels, each on the left side of its direction
    occupied = []
    outlines = []

    def level(edge):
        """The level of an edge: next to the deepest close edge on the same side."""
        return max((previous_level + 1 for previous_edge, previous_level in occupied
                    if _close(edge, previous_edge, OUTLINE_CLOSE * width)), default=0)

    for vertices in regions:
        points = to_display.transform(vertices) if vertices is not None and len(vertices) > 0 else np.empty((0, 2))
        if len(points) < 2 or np.ptp(points, axis=0).max() <= POINT_TOLERANCE:
            outlines.append(None)
            continue
        corners = _corners(points) if len(points) >= 3 else []
        if len(corners) < 3:
            # A segment (also of more collinear vertices): on the side with the lower level, to the left of the
            # direction of the edge
            edge = min((tuple(_segment(points)), tuple(_segment(points)[::-1])), key=level)
            edge_level = level(edge)
            occupied.append((edge, edge_level))
            p, q = edge
            t = (q - p) / np.linalg.norm(q - p)
            shifted = np.array(edge) + (edge_level + 0.5) * width * np.array([-t[1], t[0]])
            outlines.append(('segment', to_data.transform(shifted)))
            continue

        # A polygon (counter-clockwise): its edges inward
        edges = _edges(corners)
        edge_levels = [level(edge) for edge in edges]
        occupied += zip(edges, edge_levels)
        distances = [(edge_level + 0.5) * width for edge_level in edge_levels]
        inset = _inset(corners, distances)
        if inset is None:
            # Too small: moved inward only as far as it fits (overlapping the previous outlines, but in their order)
            fits, too_far = 0, 1
            for _ in range(20):
                factor = (fits + too_far) / 2
                if _inset(corners, [factor * distance for distance in distances]) is None:
                    too_far = factor
                else:
                    fits = factor
            inset = _inset(corners, [fits * distance for distance in distances])
            if inset is None:
                inset = corners
        outlines.append(('polygon', to_data.transform(np.vstack([inset, inset[:1]]))))
    return outlines


def _group_label(labels):
    """The label of a group of equal explanations: their labels joined by '=', of the form '<name> (<x>)' with the
    same name as '<name> (<x1> = <x2> ...)'."""
    parts = [re.fullmatch(r'(.*\S) \((.*)\)', label) for label in labels]
    if len(labels) > 1 and all(parts) and len({part[1] for part in parts}) == 1:
        return f'{parts[0][1]} ({" = ".join(part[2] for part in parts)})'
    return ' = '.join(labels)


class _Group:
    """The lines of the explanations of a group of equal ones in the legend."""

    def __init__(self, lines):
        self.lines = lines


class _GroupHandler(HandlerBase):
    """The lines of a group stacked one below another, each in the whole length, as their outlines in the plot;
    the points (without lines) side by side."""

    def create_artists(self, legend, group, xdescent, ydescent, width, height, fontsize, trans):
        points = all(line.get_linestyle() == 'None' for line in group.lines)
        lines = group.lines
        if points:
            # A point of each color and marker once (their line styles are not shown)
            styles = {}
            for line in lines:
                styles.setdefault((to_rgba(line.get_color()), line.get_marker()), line)
            lines = list(styles.values())
        n = len(lines)
        artists = []
        for i, line in enumerate(lines):
            if points:
                x, y = (i + 0.5) / n * width - xdescent, height / 2 - ydescent
                artist = Line2D([x], [y], color=line.get_color(), linestyle='none', marker=line.get_marker(),
                                markersize=line.get_markersize(), markerfacecolor=line.get_markerfacecolor())
            else:
                step = line.get_linewidth()
                y = height / 2 - ydescent + ((n - 1) / 2 - i) * step
                # The marker of a segment in the middle
                artist = Line2D([-xdescent, width / 2 - xdescent, width - xdescent], [y, y, y],
                                color=line.get_color(), linewidth=line.get_linewidth(),
                                linestyle=line.get_linestyle(), solid_capstyle='butt', dash_capstyle='butt',
                                marker=line.get_marker(), markevery=[1], markersize=line.get_markersize(),
                                markerfacecolor=line.get_markerfacecolor())
            artist.set_transform(trans)
            artists.append(artist)
        return artists


def save(series, sample, config, file, title=None, show=False):
    """Save the explanations and the sample.

    Each of the series of the explanations is (label, vertices of the region of the slice, diameter or None,
    whether the explanation is invalid); the diameter is given by a pair of points, all points with all features.
    The colors, the line styles and the markers are those of the config, by default as by styles.
    Equal regions are one entry in the legend, with their labels joined by '='.
    """
    a, b = config.var_indices
    single = len(series) == 1
    fig, axes = plt.subplots()

    class_handles = _draw_decision_regions(axes, sample, config) if config.model else []

    axes.set_xlim(-MARGIN, 1 + MARGIN)
    axes.set_ylim(-MARGIN, 1 + MARGIN)
    axes.set_aspect('equal')
    # The final position of the axes, for the outlines in the display coordinates
    axes.apply_aspect()

    colors, line_styles, markers = config.colors, config.line_styles, config.markers
    if colors is None or line_styles is None or markers is None:
        colors, line_styles, markers = styles(None, None, None, len(series), lambda msg: None)
    regions = [None if invalid else vertices for _, vertices, _, invalid in series]
    outlines = _outlines(regions, axes)

    # The legend: [[lines], [labels], suffix, [indices of the series], [diameters]]
    entries = []
    for k, (label, vertices, diameter, invalid) in enumerate(series):
        color, line_style = colors[k], line_styles[k]
        # A given marker hollow, as in plots; a point or the ends of a segment by default as a filled circle
        marker = dict(marker=markers[k], markersize=MARKER_SIZE, markerfacecolor='none') if markers[k] else {}
        line = Line2D([], [], color=color, linewidth=LINE_WIDTH, linestyle=line_style, **marker)
        point_marker = marker or dict(marker='o')
        if invalid:
            # Keep the entry in the legend, without a line: nothing is shown
            line.set_linestyle('none')
            entries.append([[line], [label], ' <null>', [k], []])
            continue

        suffix = ''
        if _is_point(vertices):
            # Hardly visible (e.g. under the sample): named in the legend, as an empty explanation
            axes.plot(vertices[:1, 0], vertices[:1, 1], color=color, zorder=2, **point_marker)
            # In the legend only the point, as shown
            line.set(linestyle='none', **point_marker)
            suffix = ' <point>'
        elif outlines[k] is not None and outlines[k][0] == 'polygon':
            outline = outlines[k][1]
            ring = np.vstack([vertices, vertices[:1]])
            axes.fill(ring[:, 0], ring[:, 1], color=color, alpha=FILL_ALPHA, linewidth=0, zorder=1)
            # The boundary itself, thin, e.g. through a sample on it, which the outline inside does not show; under
            # the outlines
            axes.plot(ring[:, 0], ring[:, 1], color=color, linewidth=BOUNDARY_WIDTH, solid_joinstyle='miter',
                      zorder=1.5)
            axes.plot(outline[:, 0], outline[:, 1], color=color, linewidth=LINE_WIDTH, linestyle=line_style,
                      solid_joinstyle='miter', dash_joinstyle='miter', dash_capstyle='butt', zorder=2,
                      markevery=slice(0, -1), **marker)
        elif len(vertices) > 0:
            # A degenerate region: a segment, beside the close previous ones
            segment = outlines[k][1] if outlines[k] is not None else vertices
            axes.plot(segment[:, 0], segment[:, 1], color=color, linewidth=LINE_WIDTH, linestyle=line_style,
                      zorder=2, **point_marker)
            line.set(**point_marker)

        diameters = []
        if diameter is not None:
            p, q = diameter
            axes.plot([p[a], q[a]], [p[b], q[b]], color=color, linewidth=LINE_WIDTH, linestyle='--', marker='o',
                      zorder=3)
            diameters.append((Line2D([], [], color=color, linewidth=LINE_WIDTH, linestyle='--', marker='o'),
                              'Diameter' if single else f'{label} (diameter)'))

        entry = None
        if len(vertices) > 0:
            entry = next((entry for entry in entries if entry[2] != ' <null>' and len(series[entry[3][0]][1]) > 0
                          and _equal(vertices, series[entry[3][0]][1])), None)
        if entry:
            entry[0].append(line)
            entry[1].append(label)
            entry[3].append(k)
            entry[4] += diameters
        else:
            entries.append([[line], [label], suffix, [k], diameters])

    handles, labels = [], []
    for lines, entry_labels, suffix, _, diameters in entries:
        handles.append(lines[0] if len(lines) == 1 else _Group(lines))
        labels.append(_group_label(entry_labels) + suffix)
        for handle, label in diameters:
            handles.append(handle)
            labels.append(label)

    if not config.exclude_sample:
        handles.append(axes.scatter([sample[a]], [sample[b]], marker='d', color=SAMPLE_COLOR, s=40, zorder=4,
                                    edgecolors='white', linewidths=0.8))
        labels.append('Sample')

    axes.set_xlabel(_axis_label(a, config.names))
    axes.set_ylabel(_axis_label(b, config.names))
    if config.domains:
        # Only the ticks are in the real units, with round values: integers if at least TICKS_MIN_INTEGERS of them
        # fit (more readable), otherwise fractions (e.g. of a domain [0,1])
        for axis, i in ((axes.xaxis, a), (axes.yaxis, b)):
            lo, hi = config.domains.lower[i], config.domains.upper[i]
            locator = MaxNLocator(integer=True, min_n_ticks=TICKS_MIN_INTEGERS)
            ticks = [v for v in locator.tick_values(lo, hi) if lo <= v <= hi]
            axis.set_ticks([(v - lo) / (hi - lo) for v in ticks], [f'{v:g}' for v in ticks])
    axes.grid(alpha=0.3)
    if title:
        axes.set_title(title)
    axes.legend(handles=handles + class_handles, labels=labels + [handle.get_label() for handle in class_handles],
                loc='best', handlelength=LEGEND_HANDLE_LENGTH, handler_map={_Group: _GroupHandler()})

    fig.savefig(file)
    if show:
        plt.show()
    plt.close(fig)
