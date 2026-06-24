/**
 * extract_chirps_monthly_fixed.js
 * ───────────────────────────────────
 * Corrected extraction of monthly CHIRPS rainfall (mm)
 * for all Nigerian states, 1983‑2022.
 */

// ── 1. Region of Interest ────────────────────────────────────
var nigeria_states = ee
  .FeatureCollection("FAO/GAUL/2015/level1")
  .filter(ee.Filter.eq("ADM0_NAME", "Nigeria"))
  .select(["ADM1_NAME", "ADM1_CODE"]); // Streamline properties

// ── 2. Load Native Daily CHIRPS and Aggregate to Monthly ─────
var startDate = ee.Date("1983-01-01");
var endDate = ee.Date("2023-01-01"); // Exclusive

var chirpsDaily = ee
  .ImageCollection("UCSB-CHG/CHIRPS/DAILY")
  .filterDate(startDate, endDate)
  .select("precipitation");

var totalMonths = endDate.difference(startDate, "month");
var monthlyDates = ee.List.sequence(0, totalMonths.subtract(1)).map(
  function (n) {
    return startDate.advance(n, "month");
  },
);

var chirpsMonthly = ee.ImageCollection(
  monthlyDates.map(function (date) {
    var t1 = ee.Date(date);
    var t2 = t1.advance(1, "month");

    // Sum daily rainfall and rename the band to 'precipitation' right here
    var monthlySum = chirpsDaily
      .filterDate(t1, t2)
      .sum()
      .rename("precipitation");

    return monthlySum.set({
      year: t1.get("year"),
      month: t1.get("month"),
      "system:time_start": t1.millis(),
    });
  }),
);

// ── 3. Map Spatial Reduction Over the Image Collection ───────
var monthlyFeatures = chirpsMonthly
  .map(function (image) {
    var year = image.get("year");
    var month = image.get("month");

    return image
      .reduceRegions({
        collection: nigeria_states,
        reducer: ee.Reducer.mean(), // Plain reducer; it inherits the band name 'precipitation'
        scale: 5566,
        crs: "EPSG:4326",
      })
      .map(function (feature) {
        return feature.set({
          year: year,
          month: month,
        });
      });
  })
  .flatten();

// ── 4. Export as CSV ──────────────────────────────────────────
Export.table.toDrive({
  collection: monthlyFeatures,
  description: "chirps_monthly_nigeria_fixed",
  folder: "YieldWatch_Research",
  fileFormat: "CSV",
  selectors: [
    "ADM1_NAME",
    "ADM1_CODE",
    "year",
    "month",
    "precipitation",
  ],
});

print(
  "Fixed task generated successfully! Click 'Run' in the Tasks tab.",
);
