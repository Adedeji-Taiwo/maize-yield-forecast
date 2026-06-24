/**
 * PROJECT: NigeriaYieldWatch Research Figure Generation
 * GOAL: Generate publication-ready (a) Temperature, (b) Rainfall,
 *       (c) DEM, (d) Peak LST
 * 20-Year Baseline: 2003-2022
 */

// ── 1. AREA OF INTEREST ────────────────────────────────────────
var nigeria = ee
  .FeatureCollection("FAO/GAUL/2015/level0")
  .filter(ee.Filter.eq("ADM0_NAME", "Nigeria"));

Map.centerObject(nigeria, 6);

// ── 2. DATASETS ────────────────────────────────────────────────

// (a) Temperature — WorldClim annual mean
var climate = ee.Image("WORLDCLIM/V1/BIO").clip(nigeria);
var temp = climate.select("bio01").multiply(0.1);

// (b) Rainfall — CHIRPS 20-year annual mean
var precip = ee
  .ImageCollection("UCSB-CHG/CHIRPS/DAILY")
  .filterDate("2003-01-01", "2022-12-31")
  .sum()
  .divide(20)
  .clip(nigeria);

// (c) Elevation — SRTM
var dem = ee.Image("USGS/SRTMGL1_003").clip(nigeria).toFloat();

// (d) Peak LST — MODIS MOD11A2, June-August mean 2003-2022
var lstCollection = ee
  .ImageCollection("MODIS/061/MOD11A2")
  .filterDate("2003-01-01", "2022-12-31")
  .filter(ee.Filter.calendarRange(6, 8, "month"))
  .select("LST_Day_1km");

var peakLst = lstCollection
  .mean()
  .multiply(0.02)
  .subtract(273.15)
  .clip(nigeria);

// ── 3. VISUALIZATION PARAMETERS ────────────────────────────────

// (a) Temperature — blue-yellow-red, bold endpoints
var tempVis = {
  min: 22,
  max: 30,
  palette: [
    "2166ac",
    "4393c3",
    "92c5de",
    "d1e5f0",
    "ffffbf",
    "fee090",
    "fc8d59",
    "d73027",
    "b2182b",
  ],
};

// (b) Rainfall — white-teal-darkblue, bold
var precipVis = {
  min: 400,
  max: 2500,
  palette: [
    "fff7bc",
    "fee391",
    "fec44f",
    "fe9929",
    "41b6c4",
    "1d91c0",
    "225ea8",
    "253494",
    "081d58",
  ],
};

// (c) DEM — bold terrain: deep green → tan → white peaks
var demVis = {
  min: 0,
  max: 1500,
  palette: [
    "1a6b1a",
    "4caf50",
    "a5d6a7",
    "fff176",
    "ffb74d",
    "8d6e63",
    "eeeeee",
  ],
};

// (d) Peak LST — blue-yellow-deepred, IPCC heat palette
var lstVis = {
  min: 25,
  max: 45,
  palette: [
    "313695",
    "4575b4",
    "74add1",
    "abd9e9",
    "ffffbf",
    "fdae61",
    "f46d43",
    "d73027",
    "a50026",
  ],
};

// ── 4. DISPLAY ON MAP ──────────────────────────────────────────
Map.addLayer(temp, tempVis, "(a) Mean Annual Temperature");
Map.addLayer(precip, precipVis, "(b) Annual Precipitation");
Map.addLayer(dem, demVis, "(c) Elevation (DEM)");
Map.addLayer(peakLst, lstVis, "(d) Mean Peak LST (Jun-Aug)");

// Nigeria border outline
var outline = ee.Image().byte().paint({
  featureCollection: nigeria,
  color: 1,
  width: 2,
});
Map.addLayer(outline, { palette: ["000000"] }, "Nigeria Border");

// ── 5. EXPORT ALL FOUR TO GOOGLE DRIVE ────────────────────────
var region = nigeria.geometry();

Export.image.toDrive({
  image: temp,
  description: "Nigeria_Temp_Final",
  folder: "YieldWatch_Research",
  scale: 1000,
  region: region,
  maxPixels: 1e10,
});

Export.image.toDrive({
  image: precip,
  description: "Nigeria_Precip_Final",
  folder: "YieldWatch_Research",
  scale: 1000,
  region: region,
  maxPixels: 1e10,
});

Export.image.toDrive({
  image: dem,
  description: "Nigeria_DEM_Final",
  folder: "YieldWatch_Research",
  scale: 1000,
  region: region,
  maxPixels: 1e10,
});

Export.image.toDrive({
  image: peakLst,
  description: "Nigeria_Peak_LST_Final",
  folder: "YieldWatch_Research",
  scale: 1000,
  region: region,
  maxPixels: 1e10,
});

print("4 export tasks ready. Check the TASKS tab to start them.");
