/**
 * extract_ndvi_dynamic_phenology_fixed.js
 * ───────────────────────────────────────
 * Fixed and optimized dynamic phenological maize-specific NDVI extraction (2003-2022).
 * Formats outputs cleanly into a single row per year/state.
 */

var nigeria_states = ee
  .FeatureCollection("FAO/GAUL/2015/level1")
  .filter(ee.Filter.eq("ADM0_NAME", "Nigeria"))
  .select(["ADM1_NAME", "ADM1_CODE"]);

// ── 1. Static maize mask (WorldCereal 2021) ──────────────────
var worldcereal = ee
  .ImageCollection("ESA/WorldCereal/2021/MODELS/v100")
  .filter(ee.Filter.eq("product", "maize"))
  .filterBounds(nigeria_states.geometry())
  .mosaic()
  .select("classification")
  .eq(100);

var maize_base = worldcereal.reproject({
  crs: "SR-ORG:6974",
  scale: 463.3127165275,
});

// ── 2. MODIS NDVI Collection (FIX: Keep both required bands) ─
var modis_ndvi = ee
  .ImageCollection("MODIS/061/MOD13A3")
  .select(["NDVI", "SummaryQA"]);

function mask_quality(img) {
  var qa = img.select("SummaryQA");
  var ndvi = img.select("NDVI");
  return img
    .updateMask(ndvi.gte(-2000).and(qa.lte(1)))
    .select("NDVI");
}

// ── 3. Years and windows ─────────────────────────────────────
var years = ee.List.sequence(2003, 2022);

var windows = {
  early: { start: "-04-01", end: "-05-31" },
  peak: { start: "-06-01", end: "-08-31" },
  late: { start: "-09-01", end: "-10-31" },
};

// ── 4. Process each year ─────────────────────────────────────
var all_features = ee
  .FeatureCollection(
    years.map(function (year) {
      var y = ee.Number(year).format("%d");

      // Load whole-season imagery
      var ndvi_col = modis_ndvi
        .filterDate(
          ee.String(y).cat(windows.early.start),
          ee.String(y).cat(windows.late.end),
        )
        .map(mask_quality);

      // Compute composites natively, then scale at the end
      var early_img = ndvi_col
        .filterDate(
          ee.String(y).cat(windows.early.start),
          ee.String(y).cat(windows.early.end),
        )
        .mean()
        .multiply(0.0001);

      var peak_col = ndvi_col.filterDate(
        ee.String(y).cat(windows.peak.start),
        ee.String(y).cat(windows.peak.end),
      );
      var peak_max = peak_col.max().multiply(0.0001);
      var peak_mean = peak_col.mean().multiply(0.0001);

      var late_img = ndvi_col
        .filterDate(
          ee.String(y).cat(windows.late.start),
          ee.String(y).cat(windows.late.end),
        )
        .mean()
        .multiply(0.0001);

      // ── Dynamic phenology mask calculation ──────────────────
      var amplitude = peak_max.subtract(early_img);
      var dynamic_mask = maize_base
        .and(peak_max.gt(0.45))
        .and(amplitude.gt(0.15))
        .and(late_img.gt(0.3));

      // Final seasonal composites (masked) and renamed for clear columns
      var early_masked = early_img
        .updateMask(dynamic_mask)
        .rename("NDVI_early_maize");
      var peak_masked = peak_mean
        .updateMask(dynamic_mask)
        .rename("NDVI_peak_maize");
      var late_masked = late_img
        .updateMask(dynamic_mask)
        .rename("NDVI_late_maize");

      // Track the count of active maize pixels this year for data validation
      var active_pixels = dynamic_mask.rename("active_maize_pixels");

      // Combine into a multi-band image for a fast single reduction
      var combined_image = early_masked
        .addBands(peak_masked)
        .addBands(late_masked)
        .addBands(active_pixels);

      var scale = 463.3127165275;
      var crs = "SR-ORG:6974";

      // Single spatial reduction step per loop iteration
      return combined_image
        .reduceRegions({
          collection: nigeria_states,
          reducer: ee.Reducer.mean(),
          scale: scale,
          crs: crs,
          tileScale: 4,
        })
        .map(function (f) {
          return f.set("year", year);
        });
    }),
  )
  .flatten();

// ── 5. Export formatted table to Drive ───────────────────────
Export.table.toDrive({
  collection: all_features,
  description: "ndvi_dynamic_phenology_nigeria_pivoted",
  folder: "YieldWatch_Research",
  fileFormat: "CSV",
  selectors: [
    "ADM1_NAME",
    "ADM1_CODE",
    "year",
    "NDVI_early_maize",
    "NDVI_peak_maize",
    "NDVI_late_maize",
    "active_maize_pixels",
  ],
});

print(
  "Q1 Dynamic Phenology script corrected. Click 'Run' in the Tasks panel.",
);
