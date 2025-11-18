# **EvaNet-Lite: Physics-Guided Flood Segmentation with DEM-Aware U-Net**

## **1. Overview**

EvaNet-Lite is a lightweight, first-principles re-implementation of terrain-aware flood segmentation. Standard CNN-based models rely solely on appearance (RGB/SAR), which makes them fragile in the presence of noise, cloud cover, shadows, vegetation, or imperfect labels.

EvaNet-Lite takes the opposite approach:

* Floods follow **physics**, not only **textures**.
* Water accumulates in **low-lying areas**.
* Isolated high-elevation “flood pixels” are physically **implausible**.

By fusing Digital Elevation Models (DEM) and image features, and by penalizing predictions that violate terrain constraints, EvaNet-Lite produces more consistent, physics-aligned flood maps.

---

## **2. Key Ideas (First Principles)**

### **A. Appearance alone is insufficient**

* RGB and SAR images contain noise, artifacts, and ambiguities.
* Segmentation labels often include misaligned polygons and annotation errors.
* A purely visual U-Net will overfit to noise and generate false positives.

### **B. Flooding obeys terrain-driven physics**

* Water flows downhill and pools in depressions.
* Terrain strongly shapes flood extent.
* Predictions must respect elevation gradients.

### **C. ML should integrate domain knowledge**

* DEM provides the missing structural context.
* Elevation features should guide—but not replace—image-based cues.
* Physics constraints can be encoded as auxiliary losses.

EvaNet-Lite operationalizes these principles in a small, readable architecture.

---

## **3. Model Architecture**

### **U-Net Backbone**

* Standard encoder–decoder for dense segmentation.
* Learns appearance cues from SAR or RGB imagery.

### **DEM Encoder**

* Lightweight CNN that extracts multi-scale elevation features.
* Produces hierarchical terrain representations aligned with U-Net scales.

### **DEM-Aware Gating**

* DEM features inject into decoder blocks.
* Gates amplify flood evidence in low-lying areas and suppress it in high regions.

### **Physics-Inspired Loss**

* Penalizes predictions of flooded pixels that sit **higher** than their neighbors.
* Encourages spatial consistency and hydrological plausibility.

---

## **4. Pipeline Flowchart**

```mermaid
flowchart TD

A[Satellite Image: SAR or RGB] --> B[UNet Encoder]
F[DEM Tile] --> G[DEM Encoder]

B --> C[UNet Decoder]
G --> H[DEM Guided Gates]
H --> C

C --> I[Segmentation Logits]

I --> J[Segmentation Loss: BCE plus Dice]
I --> K[Physics Loss: Uphill Flood Penalty]

J --> L[Total Loss]
K --> L

L --> M[Backpropagation and Optimization]

```

---

## **5. Features**

* **Multi-modal fusion** (image + DEM)
* **DEM-guided gating layers**
* **Physics-aware regularization**
* **Modular PyTorch design**
* **CSV-based reproducible dataset loader**
* **Config-driven training pipeline**

---

## **6. Dataset Requirements**

You need **three aligned elements per sample**:

* **Image** (e.g., Sentinel-1 SAR chip)
* **DEM chip** (clipped and resampled SRTM/Copernicus DEM)
* **Flood mask** (binary ground truth)

A CSV file maps each row to:

```
image_path, dem_path, mask_path
```

---

## **7. Why This is a Faithful “EvaNet-Lite”**

EvaNet-Lite captures the core innovations of full EvaNet while remaining small and readable:

* **Elevation-aware feature injection** → via DEM gating
* **Physics-guided consistency** → via uphill-flood loss
* **Terrain-informed representation** → via DEM encoder
* **Multi-source fusion** → image + DEM

You get a compact but research-consistent version of EvaNet that can be extended to spatiotemporal modeling, uncertainty quantification, or multi-sensor fusion.

---

## **8. Intended Use**

* Research baselines for terrain-aware segmentation
* Prototyping physics-guided deep learning
* Environmental monitoring and disaster response
* Teaching/demo architecture for knowledge-infused ML

---

