// 1. Get Africa and Nigeria boundaries using the LSIB dataset
// This dataset is better for continent-wide filtering
var world = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017");

// Select all countries in the Africa region automatically
var africaCont = world.filter(ee.Filter.eq("wld_rgn", "Africa"));

// Select Nigeria specifically
var nigeria = africaCont.filter(
  ee.Filter.eq("country_na", "Nigeria"),
);

// 2. Prepare for Visualization (The rest of your code remains the same)
var africaImage = ee
  .Image()
  .paint(africaCont, 0)
  .visualize({ palette: ["#D3D3D3"] });
var nigeriaImage = ee
  .Image()
  .paint(nigeria, 0)
  .visualize({ palette: ["#FF0000"] });

var finalInset = africaImage.blend(nigeriaImage);

// 3. Display and Export
Map.centerObject(nigeria, 3);
Map.addLayer(finalInset, {}, "Fixed Africa Inset");

var exportBounds = ee.Geometry.Rectangle([-20, -35, 55, 40]);

Export.image.toDrive({
  image: finalInset,
  description: "Nigeria_Location_Inset_Fixed",
  folder: "YieldWatch_Research",
  scale: 5000,
  region: exportBounds,
  fileFormat: "GeoTIFF",
});
