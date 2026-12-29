# Nested areas and H3

A **level** is a layer of areas. Fine level $f$ is **nested** in coarse level $c$ if each fine unit lies in one coarse unit and they fill it. `connections.connection_report` measures it ($|\cdot|$ = area, $p(i)$ = parent of unit $i$):

$$
\text{contained}=\frac{\sum_i|f_i\cap c_{p(i)}|}{\sum_i|f_i|},\qquad\text{ratio}_j=\frac{\sum_{p(i)=j}|f_i|}{|c_j|}
$$

Polygons are matched against coarse units grown by `tol_m` (100 m), to absorb boundary noise. `is_complete` allows 2 %. With H3 or rasters, unit centres are used.

**H3** is a global hexagon grid, resolutions 0-15 ([Sahr et al. 2003](references.md#sahr)). Each step has 7 times more cells: $A_r\approx A_{r-1}/7$; resolution 9 averages 0.105 km². Child hexagons only approximately fit their parent. All six neighbours are about equally far, unlike squares ([Birch et al. 2007](references.md#birch)). `h3_cells` covers an area.

**Example.** Cambridge, MA: a 16 km² area needs about $16/0.105\approx150$ resolution-9 cells.
