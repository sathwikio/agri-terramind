import { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { resolveRasterUrl } from "../guards";
import type { LayerId, ObservedFrame, TwinIndex, TwinUnit, ViewMode } from "../types";

interface MapCanvasProps {
  viewMode: ViewMode;
  index: TwinIndex;
  selectedUnit: TwinUnit;
  activeLayer: LayerId;
  activeFrame: ObservedFrame | null;
  opacity: number;
  terrain3D: boolean;
  focusTrigger: number;
  leftPanelOpen: boolean;
  rightPanelOpen: boolean;
  bottomBarHeight: number;
  onSelectUnit: (unitId: string) => void;
}

const BASEMAP_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    esriImagery: {
      type: "raster",
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      attribution: "Imagery © Esri, Maxar, Earthstar Geographics, GIS User Community",
    },
  },
  layers: [
    {
      id: "esri-imagery-base",
      type: "raster",
      source: "esriImagery",
      minzoom: 0,
      maxzoom: 19,
    },
  ],
};

function buildFocusMaskGeoJSON(
  quad: [[number, number], [number, number], [number, number], [number, number]]
): GeoJSON.FeatureCollection {
  const outerRing: [number, number][] = [
    [-180, -85],
    [180, -85],
    [180, 85],
    [-180, 85],
    [-180, -85],
  ];
  const holeRing: [number, number][] = [...quad, quad[0]].reverse();
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {},
        geometry: {
          type: "Polygon",
          coordinates: [outerRing, holeRing],
        },
      },
    ],
  };
}

interface ActivePatchBitmap {
  key: string;
  width: number;
  height: number;
  data: Uint8ClampedArray;
  quad: [[number, number], [number, number], [number, number], [number, number]];
  categorical: boolean;
}

const activePatchStore: { current: ActivePatchBitmap | null } = { current: null };
let protocolRegistered = false;

function tile2lon(x: number, z: number): number {
  return (x / 2 ** z) * 360 - 180;
}

function tile2lat(y: number, z: number): number {
  const n = Math.PI - (2 * Math.PI * y) / 2 ** z;
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

function ensurePatchTileProtocol(): void {
  if (protocolRegistered) return;
  protocolRegistered = true;
  maplibregl.addProtocol("patch-tile", async (params) => {
    const match = params.url.match(/patch-tile:\/\/[^/]+\/(\d+)\/(\d+)\/(\d+)/);
    const bmp = activePatchStore.current;
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext("2d");
    if (!match || !bmp || !ctx) {
      const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"));
      return { data: blob ? await blob.arrayBuffer() : new ArrayBuffer(0) };
    }

    const z = Number(match[1]);
    const tx = Number(match[2]);
    const ty = Number(match[3]);

    const west = tile2lon(tx, z);
    const east = tile2lon(tx + 1, z);
    const north = tile2lat(ty, z);
    const south = tile2lat(ty + 1, z);

    const [tl, tr, br, bl] = bmp.quad;
    const minLon = Math.min(tl[0], tr[0], br[0], bl[0]);
    const maxLon = Math.max(tl[0], tr[0], br[0], bl[0]);
    const minLat = Math.min(tl[1], tr[1], br[1], bl[1]);
    const maxLat = Math.max(tl[1], tr[1], br[1], bl[1]);

    if (east < minLon || west > maxLon || north < minLat || south > maxLat) {
      const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"));
      return { data: blob ? await blob.arrayBuffer() : new ArrayBuffer(0) };
    }

    // Affine mapping from (lon, lat) relative to TL using basis u = TR - TL, v = BL - TL
    const ux = tr[0] - tl[0];
    const uy = tr[1] - tl[1];
    const vx = bl[0] - tl[0];
    const vy = bl[1] - tl[1];
    const det = ux * vy - uy * vx;

    const imgData = ctx.createImageData(256, 256);
    const out = imgData.data;
    const src = bmp.data;
    const sw = bmp.width;
    const sh = bmp.height;

    if (Math.abs(det) > 1e-12) {
      for (let py = 0; py < 256; py++) {
        const lat = tile2lat(ty + (py + 0.5) / 256, z);
        for (let px = 0; px < 256; px++) {
          const lon = west + ((px + 0.5) / 256) * (east - west);
          const dx = lon - tl[0];
          const dy = lat - tl[1];
          const u = (dx * vy - dy * vx) / det;
          const v = (ux * dy - uy * dx) / det;
          if (u >= 0 && u < 1 && v >= 0 && v < 1) {
            const sx = Math.min(sw - 1, Math.max(0, Math.floor(u * sw)));
            const sy = Math.min(sh - 1, Math.max(0, Math.floor(v * sh)));
            const sIdx = (sy * sw + sx) * 4;
            const dIdx = (py * 256 + px) * 4;
            out[dIdx] = src[sIdx];
            out[dIdx + 1] = src[sIdx + 1];
            out[dIdx + 2] = src[sIdx + 2];
            out[dIdx + 3] = src[sIdx + 3];
          }
        }
      }
      ctx.putImageData(imgData, 0, 0);
    }

    const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"));
    return { data: blob ? await blob.arrayBuffer() : new ArrayBuffer(0) };
  });
}

export function MapCanvas({
  viewMode,
  index,
  selectedUnit,
  activeLayer,
  activeFrame,
  opacity,
  terrain3D,
  focusTrigger,
  leftPanelOpen,
  rightPanelOpen,
  bottomBarHeight,
  onSelectUnit,
}: MapCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [mapReady, setMapReady] = useState(false);
  const [terrainFallback, setTerrainFallback] = useState(false);

  const computePadding = () => ({
    top: 24,
    bottom: bottomBarHeight + 48,
    left: leftPanelOpen ? 276 : 24,
    right: rightPanelOpen ? 352 : 24,
  });

  // Initialize MapLibre GL JS once with flatter default camera for clear crop interpretation
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    ensurePatchTileProtocol();
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: BASEMAP_STYLE,
      center: selectedUnit.wgs84_centroid,
      zoom: 13.7,
      pitch: 24,
      bearing: 0,
      maxPitch: 60,
      attributionControl: false,
      canvasContextAttributes: { antialias: true, preserveDrawingBuffer: true },
    });
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
    map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

    map.on("load", () => {
      // Real open AWS Terrarium DEM source (SRTM / EU-DEM / ALOS)
      try {
        map.addSource("terrarium-dem", {
          type: "raster-dem",
          tiles: [index.terrain_source.tile_url],
          tileSize: 256,
          encoding: "terrarium",
          maxzoom: 14,
        });
        map.addLayer({
          id: "terrain-hillshade",
          type: "hillshade",
          source: "terrarium-dem",
          paint: {
            "hillshade-exaggeration": 0.35,
            "hillshade-shadow-color": "#475569",
          },
        });
      } catch {
        setTerrainFallback(true);
      }

      // Subtle exterior dimming outside the selected study area to establish focus
      map.addSource("focus-dim-mask", {
        type: "geojson",
        data: buildFocusMaskGeoJSON(selectedUnit.wgs84_quad),
      });
      map.addLayer({
        id: "focus-dim-layer",
        type: "fill",
        source: "focus-dim-mask",
        paint: {
          "fill-color": "#0f172a",
          "fill-opacity": 0.24,
        },
      });

      // All 20 official EPSG:2154 -> WGS84 PASTIS patch footprints (thin, restrained boundary)
      const features: GeoJSON.Feature[] = index.units.map((u) => ({
        type: "Feature",
        properties: {
          unit_id: u.unit_id,
          tile: u.tile,
          has_simulation: u.has_simulation,
        },
        geometry: {
          type: "Polygon",
          coordinates: [[...u.wgs84_quad, u.wgs84_quad[0]]],
        },
      }));
      map.addSource("official-footprints", {
        type: "geojson",
        data: { type: "FeatureCollection", features },
      });

      map.addLayer({
        id: "footprints-fill",
        type: "fill",
        source: "official-footprints",
        paint: {
          "fill-color": "#ffffff",
          "fill-opacity": 0.01,
        },
      });
      map.addLayer({
        id: "footprints-casing",
        type: "line",
        source: "official-footprints",
        paint: {
          "line-color": "rgba(15, 23, 42, 0.55)",
          "line-width": 2.4,
        },
      });
      map.addLayer({
        id: "footprints-outline",
        type: "line",
        source: "official-footprints",
        paint: {
          "line-color": "rgba(255, 255, 255, 0.88)",
          "line-width": 1.15,
        },
      });

      map.on("click", "footprints-fill", (e) => {
        const uid = e.features?.[0]?.properties?.unit_id;
        if (typeof uid === "string") onSelectUnit(uid);
      });
      map.on("mouseenter", "footprints-fill", () => {
        map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", "footprints-fill", () => {
        map.getCanvas().style.cursor = "";
      });

      setMapReady(true);
    });

    map.on("error", (e) => {
      if ((e as { sourceId?: string }).sourceId === "terrarium-dem") {
        setTerrainFallback(true);
      }
    });

    mapRef.current = map;
    return () => {
      setMapReady(false);
      map.remove();
      mapRef.current = null;
    };
  }, [index]);

  // Toggle 3D Terrarium terrain vs Flat 2D map
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (terrain3D && !terrainFallback && map.getSource("terrarium-dem")) {
      map.setTerrain({ source: "terrarium-dem", exaggeration: 1.2 });
      if (map.getPitch() < 12) map.easeTo({ pitch: 24, duration: 420 });
    } else {
      map.setTerrain(null);
      map.easeTo({ pitch: 0, bearing: 0, duration: 400 });
    }
  }, [terrain3D, terrainFallback, mapReady]);

  // Update exterior focus dim mask & frame selected patch cleanly within unobstructed viewport
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const maskSrc = map.getSource("focus-dim-mask") as maplibregl.GeoJSONSource | undefined;
    if (maskSrc) {
      maskSrc.setData(buildFocusMaskGeoJSON(selectedUnit.wgs84_quad));
    }
    const [tl, tr, br, bl] = selectedUnit.wgs84_quad;
    const bounds: [[number, number], [number, number]] = [
      [Math.min(tl[0], tr[0], br[0], bl[0]), Math.min(tl[1], tr[1], br[1], bl[1])],
      [Math.max(tl[0], tr[0], br[0], bl[0]), Math.max(tl[1], tr[1], br[1], bl[1])],
    ];
    map.fitBounds(bounds, {
      padding: computePadding(),
      pitch: terrain3D && !terrainFallback ? 24 : 0,
      bearing: 0,
      maxZoom: 14.3,
      duration: 650,
    });
  }, [selectedUnit.unit_id, focusTrigger, mapReady, leftPanelOpen, rightPanelOpen, bottomBarHeight]);

  // Update exact 4-corner WGS84 draped raster layer
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const { url, categorical } = resolveRasterUrl(selectedUnit, activeLayer, activeFrame);
    const sourceId = "active-patch-raster";
    const layerId = "active-patch-raster-layer";

    if (map.getLayer(layerId)) map.removeLayer(layerId);
    if (map.getSource(sourceId)) map.removeSource(sourceId);

    if (!url) return;

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !mapRef.current) return;
      const canvas = document.createElement("canvas");
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      const imgData = ctx.getImageData(0, 0, img.width, img.height);
      const cacheKey = `${selectedUnit.unit_id}_${activeLayer}_${activeFrame?.acquisition_date ?? "none"}_${Date.now()}`;
      activePatchStore.current = {
        key: cacheKey,
        width: img.width,
        height: img.height,
        data: imgData.data,
        quad: selectedUnit.wgs84_quad,
        categorical,
      };

      if (map.getLayer(layerId)) map.removeLayer(layerId);
      if (map.getSource(sourceId)) map.removeSource(sourceId);

      const [tl, tr, br, bl] = selectedUnit.wgs84_quad;
      const bounds: [number, number, number, number] = [
        Math.min(tl[0], tr[0], br[0], bl[0]) - 0.005,
        Math.min(tl[1], tr[1], br[1], bl[1]) - 0.005,
        Math.max(tl[0], tr[0], br[0], bl[0]) + 0.005,
        Math.max(tl[1], tr[1], br[1], bl[1]) + 0.005,
      ];

      map.addSource(sourceId, {
        type: "raster",
        tiles: [`patch-tile://${cacheKey}/{z}/{x}/{y}`],
        tileSize: 256,
        bounds,
        minzoom: 9,
        maxzoom: 16,
      });
      map.addLayer(
        {
          id: layerId,
          type: "raster",
          source: sourceId,
          paint: {
            "raster-opacity": opacity,
            "raster-resampling": categorical ? "nearest" : "linear",
            "raster-fade-duration": 0,
          },
        },
        "footprints-casing"
      );
      map.triggerRepaint();
    };
    img.src = url;
    return () => {
      cancelled = true;
    };
  }, [selectedUnit, activeLayer, activeFrame, mapReady]);

  // Fast opacity update without reloading image
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    if (map.getLayer("active-patch-raster-layer")) {
      map.setPaintProperty("active-patch-raster-layer", "raster-opacity", opacity);
    }
  }, [opacity, mapReady]);

  return (
    <>
      <div ref={containerRef} className="map-container" data-testid="map-canvas" />
      <div className="map-attribution-bar">
        {viewMode === "research"
          ? `Undated contextual imagery: Esri World Imagery | Dated scientific layer inside boundary (${selectedUnit.native_crs} → WGS84) | Terrain: ${
              terrain3D && !terrainFallback ? "AWS Terrarium DEM" : "Flat 2D"
            }`
          : `${selectedUnit.region_name} · Undated contextual satellite imagery (Esri) · Dated 2018–2019 scientific layer inside boundary`}
      </div>
    </>
  );
}
