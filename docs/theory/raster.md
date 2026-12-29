# Raster to polygons

A **raster** is a grid of pixels. `raster_resample.polygons.raster_to_polygons` splits each pixel count $v_p$ by overlap:

$$y_t=\sum_pv_p\frac{|p\cap t|}{\sum_u|p\cap u|}$$

The denominator is the covered part, so no count is lost. `h3_exact.raster_to_h3` applies it to H3 cells.

`h3_auto.raster_to_h3_auto` is faster and approximate. If the cell diameter ≥ pixel side, it averages pixel densities per cell (`raster_to_h3_nearest`); else it samples the pixel at the cell centre (`raster_to_h3_by_centroid`). Both rescale to the raster total.

**Example.** A 10-person pixel in Cambridge, 70 % in polygon A and 30 % in B: 7 and 3.
