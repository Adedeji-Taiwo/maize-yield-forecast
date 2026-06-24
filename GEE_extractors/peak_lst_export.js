/**
 * PROJECT: NigeriaYieldWatch Research Figure Generation
 * GOAL: Generate publication-ready Peak Land Surface Temperature (LST)
 * Dataset: MODIS LST (MOD11A2)
 * Baseline: 2003-2022, Peak Season (June - August)
 */

// 1. AREA OF INTEREST: Nigeria Administrative Boundary
var nigeria = ee
  .FeatureCollection("FAO/GAUL/2015/level0")
  .filter(ee.Filter.eq("ADM0_NAME", "Nigeria"));

Map.centerObject(nigeria, 6);

// 2. DATASET (MODIS LST Day 1km)
var lstCollection = ee
  .ImageCollection("MODIS/061/MOD11A2")
  .filterDate("2003-01-01", "2022-12-31")
  // THIS IS THE MAGIC: Only keep images from June (6) to August (8) across all years
  .filter(ee.Filter.calendarRange(6, 8, "month"))
  .select("LST_Day_1km");

// 3. CALCULATE MEAN & CONVERT TO CELSIUS
var peakLst = lstCollection
  .mean() // Average of all June-Aug images over 20 years
  .multiply(0.02) // MODIS scale factor
  .subtract(273.15) // Kelvin to Celsius
  .clip(nigeria);

// 4. VISUALIZATION PARAMETERS
// Adjusted for typical Nigerian peak temperatures (e.g., cooler in south, hotter in north)
var lstVis = {
  min: 25,
  max: 45,
  palette: [
    "#0d0887", // Deep purple (Coolest)
    "#7a0403", // Dark red
    "#cb2f44", // Crimson/Magenta
    "#f56b5c", // Orange-pink
    "#fdad32", // Orange
  ],
};

// 5. DISPLAY ON CONSOLE MAP
Map.addLayer(peakLst, lstVis, "(d) Mean Peak LST (JJA)");

// 6. ADD BORDER OUTLINE
var outline = ee.Image().byte().paint({
  featureCollection: nigeria,
  color: 1,
  width: 2,
});
Map.addLayer(outline, { palette: ["000000"] }, "Nigeria Border");

// 7. EXPORT TASK TO GOOGLE DRIVE
var region = nigeria.geometry();

Export.image.toDrive({
  image: peakLst,
  description: "Nigeria_Peak_LST_Final",
  folder: "YieldWatch_Research", // Will save to the same folder as your others
  scale: 1000, // 1km resolution to match MODIS
  region: region,
  maxPixels: 1e10,
});

print("Check the TASKS tab (top right) to start the LST export!");
