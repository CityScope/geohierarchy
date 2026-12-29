# Geocoding

Name to area and point to address, with OpenStreetMap's Nominatim ([Haklay & Weber 2008](references.md#haklay)).

| Task | Function |
|---|---|
| point to address | `geocoding.reverse_geocode` |
| point to country, subdivision | `geocoding.get_country_region` |
| name to boundary | `geocoding.get_city_geometry` |
| area holding a point | `pygeofeatures.osm.admin_boundary` |

- Names are ambiguous: the first polygon answer is taken. Check it.
- Follow the [usage policy](https://operations.osmfoundation.org/policies/nominatim/).
- Reverse results are cached by point rounded to 0.01° (~1 km).

**Example.** `get_city_geometry("Cambridge, Massachusetts, USA")`. Points (42.3736, -71.1097) and (42.3704, -71.1062) share one cached answer.
