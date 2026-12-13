"""
Shape preview panel for the ROI Placement tab (PySide6 adapter).

A thin painter over the Qt-free :mod:`~dti_alps.gui.shape_preview_model`: the
panel hands the tab's inputs and its own preview voxel size to
``build_shape_preview`` and draws the :class:`ShapePreview` it gets back. No
geometry is computed here — every voxel, outline and caption comes from the
model, which builds them with the engine's mask builders (PRD 0025).
"""

from collections.abc import Callable
from functools import partial

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .shape_preview_model import (
    ASSOCIATION_BAND,
    DEFAULT_PREVIEW_VOXEL_SIZE,
    PREVIEW_VOXEL_SIZE_RANGE,
    PREVIEW_VOXEL_SIZE_STEP,
    ShapePreview,
    build_shape_preview,
)

# Band colours follow the DEC-map convention the results viewer shows: blue for
# the through-plane projection fibres, green for the anterior-posterior
# association fibres.
_BAND_COLORS = {"Projection": QColor(60, 110, 220), "Association": QColor(50, 160, 80)}
_BAND_FILL_ALPHA = 45
_VOXEL_FILL_ALPHA = 150
_GRID_ALPHA = 50


class _ShapePreviewCanvas(QWidget):
    """Paints one :class:`ShapePreview`; holds no state but the preview itself."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._preview: ShapePreview | None = None
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def sizeHint(self) -> QSize:  # noqa: N802 -- Qt override
        return QSize(340, 340)

    def set_preview(self, preview: ShapePreview) -> None:
        self._preview = preview
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 -- Qt override
        preview = self._preview
        if preview is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Millimetres -> pixels: one uniform scale, schematic centre mid-widget.
        scale = min(
            self.width() / (2 * preview.view_half_width_mm),
            self.height() / (2 * preview.view_half_height_mm),
        )
        cx, cy = self.width() / 2, self.height() / 2
        half_height_px = preview.view_half_height_mm * scale
        voxel_px = preview.voxel_size_mm * scale
        ink = self.palette().windowText().color()

        for band in preview.bands:
            color = _BAND_COLORS[band.name]
            band_cx = cx + band.centre_x_mm * scale
            band_rect = QRectF(
                band_cx - band.width_mm * scale / 2,
                cy - half_height_px,
                band.width_mm * scale,
                2 * half_height_px,
            )
            fill = QColor(color)
            fill.setAlpha(_BAND_FILL_ALPHA)
            painter.fillRect(band_rect, fill)

            # Faint voxel grid, aligned so a voxel is centred on the band centre.
            painter.save()
            painter.setClipRect(band_rect)
            grid = QColor(ink)
            grid.setAlpha(_GRID_ALPHA)
            painter.setPen(QPen(grid, 1))
            columns = int(band_rect.width() / voxel_px / 2) + 1
            for k in range(-columns, columns + 1):
                x = band_cx + (k + 0.5) * voxel_px
                painter.drawLine(QPointF(x, band_rect.top()), QPointF(x, band_rect.bottom()))
            rows = int(half_height_px / voxel_px) + 1
            for k in range(-rows, rows + 1):
                y = cy + (k + 0.5) * voxel_px
                painter.drawLine(QPointF(band_rect.left(), y), QPointF(band_rect.right(), y))
            painter.restore()

            # The voxels the mask includes on the centroid slice.
            voxel_fill = QColor(color)
            voxel_fill.setAlpha(_VOXEL_FILL_ALPHA)
            for dx, dy in preview.voxels:
                painter.fillRect(
                    QRectF(
                        band_cx + (dx - 0.5) * voxel_px,
                        cy - (dy + 0.5) * voxel_px,
                        voxel_px,
                        voxel_px,
                    ).adjusted(0.5, 0.5, -0.5, -0.5),
                    voxel_fill,
                )

            # Drift ghosts (association ROI only), then the ideal outline on top.
            if band is ASSOCIATION_BAND:
                painter.setPen(QPen(ink, 1.2, Qt.DashLine))
                for offset_mm in preview.ghost_offsets_mm:
                    self._draw_outline(painter, preview, band_cx, cy - offset_mm * scale, scale)
            painter.setPen(QPen(ink, 2))
            self._draw_outline(painter, preview, band_cx, cy, scale)

            painter.setPen(ink)
            painter.drawText(
                QRectF(band_rect.left(), band_rect.top() + 2, band_rect.width(), 18),
                Qt.AlignHCenter | Qt.AlignTop,
                band.name,
            )

        # Millimetre scale bar, bottom-left of the schematic.
        bar_px = preview.scale_bar_mm * scale
        left = cx - preview.view_half_width_mm * scale + 6
        bottom = cy + half_height_px - 8
        painter.setPen(QPen(ink, 2))
        painter.drawLine(QPointF(left, bottom), QPointF(left + bar_px, bottom))
        painter.setPen(ink)
        painter.drawText(
            QRectF(left, bottom - 20, max(bar_px, 60), 18),
            Qt.AlignLeft | Qt.AlignBottom,
            f"{preview.scale_bar_mm:g} mm",
        )
        painter.end()

    @staticmethod
    def _draw_outline(
        painter: QPainter, preview: ShapePreview, x: float, y: float, scale: float
    ) -> None:
        """Stroke the ideal outline (circle or square) centred on pixel (x, y)."""
        half = preview.outline_half_extent_mm * scale
        rect = QRectF(x - half, y - half, 2 * half, 2 * half)
        painter.setBrush(Qt.NoBrush)
        if preview.kind == "sphere":
            painter.drawEllipse(rect)
        else:
            painter.drawRect(rect)


class ShapePreviewPanel(QGroupBox):
    """
    The preview column: voxel-size spin box, schematic canvas and captions.

    The tab calls :meth:`set_inputs` whenever the editor's draft, the drift spin
    boxes or the ROI method change. The preview voxel size is this panel's own
    input — a preview aid that is never persisted and never reaches the engine.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Shape Preview", parent)
        # build_shape_preview with the tab's inputs bound; only the voxel size is open.
        self._build: Callable[..., ShapePreview] | None = None
        layout = QVBoxLayout(self)

        voxel_row = QHBoxLayout()
        voxel_row.addWidget(QLabel("Preview voxel size (mm):"))
        low, high = PREVIEW_VOXEL_SIZE_RANGE
        self.voxel_size_spin = QDoubleSpinBox()
        self.voxel_size_spin.setDecimals(1)
        self.voxel_size_spin.setRange(low, high)
        self.voxel_size_spin.setSingleStep(PREVIEW_VOXEL_SIZE_STEP)
        self.voxel_size_spin.setValue(DEFAULT_PREVIEW_VOXEL_SIZE)
        self.voxel_size_spin.setToolTip("Isotropic voxel size used for this preview only")
        self.voxel_size_spin.valueChanged.connect(self._render)
        voxel_row.addWidget(self.voxel_size_spin)
        voxel_row.addStretch()
        layout.addLayout(voxel_row)

        self._canvas = _ShapePreviewCanvas()
        layout.addWidget(self._canvas, 1)

        self._count_label = QLabel()
        self._count_label.setWordWrap(True)
        layout.addWidget(self._count_label)
        self._z_drift_label = QLabel()
        self._z_drift_label.setWordWrap(True)
        layout.addWidget(self._z_drift_label)
        self._note_label = QLabel()
        self._note_label.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(self._note_label)

    def set_inputs(
        self, kind: str, size_mm: float, max_y_drift: int, max_z_drift: int, roi_method: str
    ) -> None:
        """Redraw for the tab's current draft shape, drift values and ROI method."""
        self._build = partial(
            build_shape_preview,
            kind=kind,
            size_mm=size_mm,
            max_y_drift=max_y_drift,
            max_z_drift=max_z_drift,
            roi_method=roi_method,
        )
        self._render()

    def _render(self) -> None:
        if self._build is None:
            return
        # Rounded to the spin box's one decimal: 1.7 must not arrive as 1.7000000000000002.
        voxel_size_mm = round(self.voxel_size_spin.value(), 1)
        preview = self._build(voxel_size_mm=voxel_size_mm)
        self._canvas.set_preview(preview)
        self._count_label.setText(f"{preview.count_caption} — {preview.snap_hint}")
        self._z_drift_label.setVisible(preview.z_drift_caption is not None)
        self._z_drift_label.setText(preview.z_drift_caption or "")
        self._note_label.setText(preview.schematic_note)
