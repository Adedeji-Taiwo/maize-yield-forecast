// Extract mean soil properties per Nigerian state from SoilGrids
var states = ee
  .FeatureCollection("FAO/GAUL/2015/level1")
  .filter(ee.Filter.eq("ADM0_NAME", "Nigeria"));

// SoilGrids 2.0 assets are multi-band ee.Images.
// We select the specific band for the 0-5cm depth layer.
// We multiply by 0.1 to convert the raw integer values into standard units:
// SOC (g/kg), pH (pH units), Clay (%), Sand (%), CEC (cmolc/kg)

var soc = ee
  .Image("projects/soilgrids-isric/soc_mean")
  .select("soc_0-5cm_mean")
  .multiply(0.1)
  .rename("SOC");

var ph = ee
  .Image("projects/soilgrids-isric/phh2o_mean")
  .select("phh2o_0-5cm_mean")
  .multiply(0.1)
  .rename("pH");

var clay = ee
  .Image("projects/soilgrids-isric/clay_mean")
  .select("clay_0-5cm_mean")
  .multiply(0.1)
  .rename("Clay");

var sand = ee
  .Image("projects/soilgrids-isric/sand_mean")
  .select("sand_0-5cm_mean")
  .multiply(0.1)
  .rename("Sand");

var cec = ee
  .Image("projects/soilgrids-isric/cec_mean")
  .select("cec_0-5cm_mean")
  .multiply(0.1)
  .rename("CEC");

// Combine all individual property layers into one multi-band image
var soilImage = soc.addBands([ph, clay, sand, cec]);

// Reduce per state to find the mean value across each polygon
var soilStats = soilImage.reduceRegions({
  collection: states,
  reducer: ee.Reducer.mean(),
  scale: 250,
  crs: "EPSG:4326",
});

// Export as CSV to Google Drive
Export.table.toDrive({
  collection: soilStats,
  description: "nigeria_soil_state_final",
  fileFormat: "CSV",
  selectors: ["ADM1_NAME", "SOC", "pH", "Clay", "Sand", "CEC"],
});
