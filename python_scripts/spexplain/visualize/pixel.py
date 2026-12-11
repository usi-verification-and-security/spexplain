# Visualization pixel: shows a point as an image
# Assumes square images with a single channel (gray scale, as in MNIST), with values in [0,1]

import math
import sys

import matplotlib.pyplot as plt

from .. import Error

# The size of a panel in inches, and the space between the panels relative to their width
PANEL_SIZE = 2.4
PANEL_SPACE = 0.05
# The height of the row of the slider in inches, added to the shown figure
SLIDER_HEIGHT = 0.7
# The height in inches added above the panels for the second line of the live title (the class)
TITLE_LINE_HEIGHT = 0.25
# The slider snaps to the sample within this distance
SLIDER_SNAP = 0.04
# The color of the title of the live point if its class differs from the class of the sample
ALERT_COLOR = 'red'


class Config:
    """The configuration of the visualization given by its parameters."""

    def __init__(self, params):
        # The sample in between the points, otherwise first
        self.center = False

        names = set()
        for param in params:
            name, *args = param.split()
            if name in names:
                raise Error(f'Duplicate parameter of pixel: {name}')
            names.add(name)
            if name == 'center' and not args:
                self.center = True
            else:
                raise Error(f'Unknown parameter of pixel: {param}')


class Live:
    """The shown sample panel turned into a live point on the segments joining the sample and the points,
    moved by a slider (the explanation is convex, so all of these points are in it and keep the class).

    The points are (title, point); the slider goes from the sample toward the first point to the left
    and toward the second one to the right, only to the right with a single point. With more than two points,
    a selector on each side of the slider chooses the point of the side.
    The class (and its probability) of the live point is shown if the model is given.
    """

    def __init__(self, idx, sample, points, model=None, class_names=None):
        self.idx = idx
        self.sample = sample
        self.points = [(title, point) for title, point in points if point is not None]
        self.model = model
        self.class_names = class_names


def image_shape(n_features):
    side = math.isqrt(n_features)
    if side * side != n_features:
        raise Error(f'Visualization pixel requires square images with a single channel, got {n_features} features')
    return side, side


def save(panels, file, show=False, live=None):
    """Save the points side by side as an image into the file, and optionally also show it.

    Each of the panels is (title, point), the point is None if the explanation is invalid (an empty panel).
    If shown, the panel of the sample of the live (see Live) is interactive; the saved image is static.
    """
    shape = next(image_shape(point.size) for _, point in panels if point is not None)
    fig, axes_row = plt.subplots(1, len(panels), figsize=(PANEL_SIZE * len(panels), PANEL_SIZE), squeeze=False,
                                 gridspec_kw={'wspace': PANEL_SPACE})
    sample_axes = None
    for axes, (title, point) in zip(axes_row[0], panels):
        if point is not None:
            image = axes.imshow(point.reshape(shape), aspect='equal', interpolation='nearest', cmap='gray',
                                vmin=0.0, vmax=1.0)
            if live is not None and point is live.sample:
                sample_axes, sample_image = axes, image
        else:
            # The same extent as of the images
            axes.set_xlim(-0.5, shape[1] - 0.5)
            axes.set_ylim(shape[0] - 0.5, -0.5)
            axes.set_aspect('equal')
        axes.set_axis_off()
        axes.set_title(title)

    # Without the margins
    fig.savefig(file, bbox_inches='tight', pad_inches=0.05)
    if show:
        # The objects of the widgets must be kept until the figure is closed
        slider = None
        if sample_axes is not None and live.points:
            slider = _LiveSlider(fig, sample_axes, sample_image, shape, live)
        plt.show()
        if slider is not None:
            slider.report()
    plt.close(fig)


def _warn(msg):
    print(f'spexplain: warning: {msg}', file=sys.stderr)


class _LiveSlider:
    """The widgets of the live point added to the figure (see Live)."""

    def __init__(self, fig, axes, image, shape, live):
        from matplotlib.widgets import Button, RadioButtons, Slider

        self.axes = axes
        self.image = image
        self.shape = shape
        self.live = live
        self.sample_title = axes.get_title()
        self.title_color = axes.title.get_color()
        two_sided = len(live.points) > 1
        # The indices of the points of the sides: left (None if one-sided), right
        self.sides = [0, 1] if two_sided else [None, 0]

        self.expected = None
        if live.model is not None:
            self.expected = int(live.model.classify(live.sample[None, :])[0])
        # The positions of the slider with a different class than of the sample (t, class), and if already warned
        self.mismatches = {}
        self.warned = False

        # The room for the slider row below the panels and for the class in the title above, keeping their sizes
        width, height = fig.get_size_inches()
        title_height = TITLE_LINE_HEIGHT if live.model is not None else 0.0
        new_height = height + SLIDER_HEIGHT + title_height
        params = fig.subplotpars
        fig.set_size_inches(width, new_height, forward=True)
        fig.subplots_adjust(bottom=(params.bottom * height + SLIDER_HEIGHT) / new_height,
                            top=1 - ((1 - params.top) * height + title_height) / new_height)

        # The slider row: [left selector] slider [right selector] [reset], in figure fractions
        row_bottom, row_height = 0.2 * SLIDER_HEIGHT / new_height, 0.6 * SLIDER_HEIGHT / new_height
        selecting = len(live.points) > 2
        # The selectors, otherwise the titles of the points at the ends
        side_width = 0.12 if selecting else 0.08
        reset_width = 0.1
        left = 0.02 + side_width
        right = 0.98 - side_width - reset_width - 0.02
        self.slider = Slider(fig.add_axes((left, row_bottom, right - left, row_height)), '',
                             -1.0 if two_sided else 0.0, 1.0, valinit=0.0)
        self.slider.valtext.set_visible(False)
        # The filled part would start at the left end, not at the sample
        self.slider.poly.set_visible(False)
        self.selectors = []
        self.labels = []
        if selecting:
            titles = [title for title, _ in live.points]
            for k, x in enumerate((left - side_width, right + 0.01)):
                selector = RadioButtons(fig.add_axes((x, 0.02 * SLIDER_HEIGHT / new_height, side_width,
                                                      0.96 * SLIDER_HEIGHT / new_height), frameon=False),
                                        titles, active=self.sides[k])
                selector.on_clicked(lambda title, k=k: self._select(k, titles.index(title)))
                self.selectors.append(selector)
        else:
            slider_axes = self.slider.ax
            if two_sided:
                self.labels.append(slider_axes.text(-0.02, 0.5, live.points[0][0], transform=slider_axes.transAxes,
                                                    ha='right', va='center'))
            self.labels.append(slider_axes.text(1.02, 0.5, live.points[self.sides[1]][0],
                                                transform=slider_axes.transAxes, ha='left', va='center'))
        self.reset = Button(fig.add_axes((0.98 - reset_width, row_bottom, reset_width, row_height)), 'sample')
        self.reset.on_clicked(lambda _: self.slider.reset())
        self.slider.on_changed(self._update)
        self._update(0.0)

    def _select(self, side, index):
        self.sides[side] = index
        self._update(self.slider.val)

    def point(self, t):
        """The live point at the position t of the slider and the index of its point (None for the sample)."""
        index = self.sides[0] if t < 0 else self.sides[1] if t > 0 else None
        if index is None:
            return self.live.sample, None
        sample = self.live.sample
        return sample + abs(t) * (self.live.points[index][1] - sample), index

    def _update(self, t):
        # Sticky sample
        if t != 0 and abs(t) < SLIDER_SNAP:
            self.slider.set_val(0.0)
            return
        x, index = self.point(t)
        self.image.set_data(x.reshape(self.shape))
        title = self.sample_title if index is None else f'{self.live.points[index][0]} {abs(t):.0%}'
        color = self.title_color
        if self.live.model is not None:
            c = int(self.live.model.classify(x[None, :])[0])
            p = self.live.model.probabilities(x[None, :])[0, c]
            title += f'\nclass {self._class_name(c)} ({p:.0%})'
            if c != self.expected:
                color = ALERT_COLOR
                self._mismatch(t, c, index)
        self.axes.set_title(title, color=color)
        self.axes.figure.canvas.draw_idle()

    def _class_name(self, c):
        names = self.live.class_names
        return f'{names[c]} ({c})' if names else str(c)

    def _mismatch(self, t, c, index):
        self.mismatches[t] = c
        if self.warned:
            return
        self.warned = True
        _warn(f'sample {self.live.idx}: the live point {self.live.points[index][0]} {abs(t):.0%} has the class '
              f'{self._class_name(c)}, not {self._class_name(self.expected)} of the sample, '
              f'although the explanation guarantees the class')

    def report(self):
        """Summarizes the positions with a different class, beyond the first one already warned about."""
        if len(self.mismatches) > 1:
            ts = sorted(self.mismatches)
            _warn(f'sample {self.live.idx}: the class differed from the sample at {len(ts)} positions '
                  f'of the slider in [{ts[0]:.2f}, {ts[-1]:.2f}] (negative toward the left point)')
