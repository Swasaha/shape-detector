// src/main.ts - Complete Shape Detection Implementation
// COPY ALL OF THIS CODE INTO YOUR main.ts FILE

/**
 * Shape Detection Algorithm Implementation
 * 
 * This program detects geometric shapes in images using:
 * 1. Edge Detection (finding outlines)
 * 2. Contour Finding (tracing shapes)
 * 3. Shape Classification (identifying what shape it is)
 * 4. Result Filtering (removing duplicates)
 */

interface Point {
  x: number;
  y: number;
}

interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Shape {
  type: 'circle' | 'square' | 'rectangle' | 'triangle' | 'pentagon';
  confidence: number;
  boundingBox: BoundingBox;
  center: Point;
  area: number;
}

interface DetectionResult {
  shapes: Shape[];
  processingTime: number;
  imageSize: { width: number; height: number };
}

class ShapeDetector {
  
  /**
   * MAIN METHOD: This is what gets called to detect shapes
   * It takes an image and returns all the shapes found in it
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();
    
    try {
      const width = imageData.width;
      const height = imageData.height;
      
      // STEP 1: Find edges in the image (like tracing with a pencil)
      const edges = this.detectEdges(imageData);
      
      // STEP 2: Find all the connected edge lines (outlines of shapes)
      const contours = this.findContours(edges, width, height);
      
      // STEP 3: Look at each outline and figure out what shape it is
      const shapes: Shape[] = [];
      const minArea = (width * height) * 0.0003; // Ignore tiny dots
      const maxArea = (width * height) * 0.95; // Ignore huge backgrounds
      
      for (const contour of contours) {
        if (contour.length < 10) continue; // Skip tiny noise
        
        const area = this.calculateArea(contour);
        
        // Filter out shapes that are too small or too big
        if (area < minArea || area > maxArea) continue;
        
        // Figure out what shape this is
        const classification = this.classifyShape(contour);
        const boundingBox = this.getBoundingBox(contour);
        const center = this.calculateCenter(contour);
        
        // Add it to our list of found shapes
        shapes.push({
          type: classification.type,
          confidence: classification.confidence,
          boundingBox,
          center,
          area
        });
      }
      
      // STEP 4: Remove duplicate detections
      const filteredShapes = this.nonMaximumSuppression(shapes);
      
      const processingTime = performance.now() - startTime;
      
      return {
        shapes: filteredShapes,
        processingTime,
        imageSize: { width, height }
      };
    } catch (error) {
      console.error('Shape detection error:', error);
      const processingTime = performance.now() - startTime;
      return {
        shapes: [],
        processingTime,
        imageSize: { width: imageData.width, height: imageData.height }
      };
    }
  }
  
  /**
   * EDGE DETECTION: Find where colors change in the image
   * This helps us see the outlines of shapes
   */
  private detectEdges(imageData: ImageData): number[][] {
    const width = imageData.width;
    const height = imageData.height;
    const data = imageData.data;
    
    // Convert colored image to black and white (grayscale)
    const gray = new Array(height).fill(0).map(() => new Array(width).fill(0));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        // Formula for converting RGB to grayscale
        gray[y][x] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      }
    }
    
    // Blur the image slightly to reduce noise
    const blurred = this.gaussianBlur(gray, width, height);
    
    // Find edges using Sobel operator (detects changes in brightness)
    const edges = new Array(height).fill(0).map(() => new Array(width).fill(0));
    
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        // Check horizontal changes
        const gx = 
          -1 * blurred[y-1][x-1] + 1 * blurred[y-1][x+1] +
          -2 * blurred[y][x-1]   + 2 * blurred[y][x+1] +
          -1 * blurred[y+1][x-1] + 1 * blurred[y+1][x+1];
        
        // Check vertical changes
        const gy = 
          -1 * blurred[y-1][x-1] - 2 * blurred[y-1][x] - 1 * blurred[y-1][x+1] +
           1 * blurred[y+1][x-1] + 2 * blurred[y+1][x] + 1 * blurred[y+1][x+1];
        
        // Combine horizontal and vertical changes
        edges[y][x] = Math.sqrt(gx * gx + gy * gy);
      }
    }
    
    // Convert to pure black and white (0 or 255)
    const threshold = this.calculateOtsuThreshold(edges, width, height);
    
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        edges[y][x] = edges[y][x] > threshold ? 255 : 0;
      }
    }
    
    return edges;
  }
  
  /**
   * GAUSSIAN BLUR: Smooth the image to reduce noise
   */
  private gaussianBlur(gray: number[][], width: number, height: number): number[][] {
    const kernel = [
      [1/16, 2/16, 1/16],
      [2/16, 4/16, 2/16],
      [1/16, 2/16, 1/16]
    ];
    
    const result = new Array(height).fill(0).map(() => new Array(width).fill(0));
    
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let sum = 0;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            sum += gray[y + ky][x + kx] * kernel[ky + 1][kx + 1];
          }
        }
        result[y][x] = sum;
      }
    }
    
    return result;
  }
  
  /**
   * OTSU'S THRESHOLD: Automatically find the best threshold value
   */
  private calculateOtsuThreshold(edges: number[][], width: number, height: number): number {
    // Count how many pixels have each brightness level
    const histogram = new Array(256).fill(0);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const val = Math.min(255, Math.max(0, Math.floor(edges[y][x])));
        histogram[val]++;
      }
    }
    
    const total = width * height;
    let sum = 0;
    for (let i = 0; i < 256; i++) {
      sum += i * histogram[i];
    }
    
    let sumB = 0;
    let wB = 0;
    let maxVariance = 0;
    let threshold = 0;
    
    for (let i = 0; i < 256; i++) {
      wB += histogram[i];
      if (wB === 0) continue;
      
      const wF = total - wB;
      if (wF === 0) break;
      
      sumB += i * histogram[i];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const variance = wB * wF * (mB - mF) * (mB - mF);
      
      if (variance > maxVariance) {
        maxVariance = variance;
        threshold = i;
      }
    }
    
    return Math.max(threshold, 30); // Minimum threshold
  }
  
  /**
   * FIND CONTOURS: Trace all the edge lines to create shape outlines
   */
  private findContours(edges: number[][], width: number, height: number): Point[][] {
    const visited = new Array(height).fill(0).map(() => new Array(width).fill(false));
    const contours: Point[][] = [];
    
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (edges[y][x] > 0 && !visited[y][x]) {
          const contour = this.traceContour(edges, visited, x, y, width, height);
          if (contour.length >= 20) { // Only keep substantial contours
            contours.push(contour);
          }
        }
      }
    }
    
    return contours;
  }
  
  /**
   * TRACE CONTOUR: Follow connected edge pixels
   */
  private traceContour(
    edges: number[][], 
    visited: boolean[][], 
    startX: number, 
    startY: number, 
    width: number, 
    height: number
  ): Point[] {
    const contour: Point[] = [];
    const stack: Point[] = [{ x: startX, y: startY }];
    
    while (stack.length > 0) {
      const p = stack.pop()!;
      
      // Check if we're out of bounds
      if (p.x < 0 || p.x >= width || p.y < 0 || p.y >= height) continue;
      if (visited[p.y][p.x] || edges[p.y][p.x] === 0) continue;
      
      visited[p.y][p.x] = true;
      contour.push(p);
      
      // Check all 8 surrounding pixels
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          stack.push({ x: p.x + dx, y: p.y + dy });
        }
      }
    }
    
    return contour;
  }
  
  /**
   * CLASSIFY SHAPE: Figure out what type of shape this is
   */
  private classifyShape(contour: Point[]): { type: Shape['type']; confidence: number } {
    const perimeter = this.calculatePerimeter(contour);
    const area = this.calculateArea(contour);
    
    // Simplify the contour to a polygon
    const epsilon = 0.04 * perimeter;
    const approx = this.approximatePolygon(contour, epsilon);
    const vertices = approx.length;
    
    // Calculate circularity (1.0 = perfect circle)
    const circularity = (4 * Math.PI * area) / (perimeter * perimeter);
    
    // CIRCLE: High circularity score
    if (circularity > 0.75) {
      const confidence = Math.min(0.95, 0.75 + circularity * 0.2);
      return { type: 'circle', confidence };
    }
    
    // TRIANGLE: 3 corners
    if (vertices === 3) {
      return { type: 'triangle', confidence: 0.90 };
    } 
    // SQUARE or RECTANGLE: 4 corners
    else if (vertices === 4) {
      const bbox = this.getBoundingBox(contour);
      const aspectRatio = Math.max(bbox.width, bbox.height) / Math.min(bbox.width, bbox.height);
      
      if (aspectRatio < 1.20) {
        return { type: 'square', confidence: 0.92 };
      } else {
        return { type: 'rectangle', confidence: 0.90 };
      }
    } 
    // PENTAGON: 5 corners
    else if (vertices === 5) {
      return { type: 'pentagon', confidence: 0.88 };
    } 
    // CIRCLE: Many corners but round shape
    else if (vertices > 6 && circularity > 0.6) {
      return { type: 'circle', confidence: 0.85 };
    }
    
    // Fallback: Best guess based on vertices
    if (vertices < 4) return { type: 'triangle', confidence: 0.65 };
    if (vertices === 4) return { type: 'rectangle', confidence: 0.70 };
    if (vertices === 5 || vertices === 6) return { type: 'pentagon', confidence: 0.70 };
    return { type: 'circle', confidence: 0.60 };
  }
  
  /**
   * APPROXIMATE POLYGON: Simplify contour to main corners
   * Uses Douglas-Peucker algorithm
   */
  private approximatePolygon(contour: Point[], epsilon: number): Point[] {
    if (contour.length < 3) return contour;
    
    let maxDist = 0;
    let maxIndex = 0;
    const end = contour.length - 1;
    
    for (let i = 1; i < end; i++) {
      const dist = this.perpendicularDistance(contour[i], contour[0], contour[end]);
      if (dist > maxDist) {
        maxDist = dist;
        maxIndex = i;
      }
    }
    
    if (maxDist > epsilon) {
      const left = this.approximatePolygon(contour.slice(0, maxIndex + 1), epsilon);
      const right = this.approximatePolygon(contour.slice(maxIndex), epsilon);
      return [...left.slice(0, -1), ...right];
    }
    
    return [contour[0], contour[end]];
  }
  
  /**
   * PERPENDICULAR DISTANCE: Distance from point to line
   */
  private perpendicularDistance(point: Point, lineStart: Point, lineEnd: Point): number {
    const dx = lineEnd.x - lineStart.x;
    const dy = lineEnd.y - lineStart.y;
    const mag = Math.sqrt(dx * dx + dy * dy);
    
    if (mag < 1e-6) {
      return Math.sqrt((point.x - lineStart.x) ** 2 + (point.y - lineStart.y) ** 2);
    }
    
    const u = ((point.x - lineStart.x) * dx + (point.y - lineStart.y) * dy) / (mag * mag);
    const closestX = lineStart.x + u * dx;
    const closestY = lineStart.y + u * dy;
    
    return Math.sqrt((point.x - closestX) ** 2 + (point.y - closestY) ** 2);
  }
  
  /**
   * CALCULATE PERIMETER: Total distance around the shape
   */
  private calculatePerimeter(contour: Point[]): number {
    let perimeter = 0;
    for (let i = 0; i < contour.length; i++) {
      const p1 = contour[i];
      const p2 = contour[(i + 1) % contour.length];
      perimeter += Math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2);
    }
    return perimeter;
  }
  
  /**
   * CALCULATE AREA: Total space inside the shape
   * Uses the Shoelace formula
   */
  private calculateArea(contour: Point[]): number {
    let area = 0;
    for (let i = 0; i < contour.length; i++) {
      const p1 = contour[i];
      const p2 = contour[(i + 1) % contour.length];
      area += p1.x * p2.y - p2.x * p1.y;
    }
    return Math.abs(area) / 2;
  }
  
  /**
   * GET BOUNDING BOX: Rectangle that contains the shape
   */
  private getBoundingBox(contour: Point[]): BoundingBox {
    let minX = Infinity, minY = Infinity;
    let maxX = -Infinity, maxY = -Infinity;
    
    for (const p of contour) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    
    return {
      x: minX,
      y: minY,
      width: maxX - minX,
      height: maxY - minY
    };
  }
  
  /**
   * CALCULATE CENTER: Middle point of the shape
   */
  private calculateCenter(contour: Point[]): Point {
    const sum = contour.reduce(
      (acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), 
      { x: 0, y: 0 }
    );
    return { 
      x: sum.x / contour.length, 
      y: sum.y / contour.length 
    };
  }
  
  /**
   * NON-MAXIMUM SUPPRESSION: Remove duplicate detections
   */
  private nonMaximumSuppression(shapes: Shape[]): Shape[] {
    if (shapes.length === 0) return shapes;
    
    // Sort by confidence (best first)
    shapes.sort((a, b) => b.confidence - a.confidence);
    
    const keep: Shape[] = [];
    const suppressed = new Set<number>();
    
    for (let i = 0; i < shapes.length; i++) {
      if (suppressed.has(i)) continue;
      
      keep.push(shapes[i]);
      
      // Remove overlapping shapes with lower confidence
      for (let j = i + 1; j < shapes.length; j++) {
        if (suppressed.has(j)) continue;
        
        const iou = this.calculateIoU(shapes[i].boundingBox, shapes[j].boundingBox);
        
        if (iou > 0.5) { // More than 50% overlap
          suppressed.add(j);
        }
      }
    }
    
    return keep;
  }
  
  /**
   * CALCULATE IOU: How much two boxes overlap
   * (Intersection over Union)
   */
  private calculateIoU(box1: BoundingBox, box2: BoundingBox): number {
    const x1 = Math.max(box1.x, box2.x);
    const y1 = Math.max(box1.y, box2.y);
    const x2 = Math.min(box1.x + box1.width, box2.x + box2.width);
    const y2 = Math.min(box1.y + box1.height, box2.y + box2.height);
    
    if (x2 < x1 || y2 < y1) return 0;
    
    const intersection = (x2 - x1) * (y2 - y1);
    const area1 = box1.width * box1.height;
    const area2 = box2.width * box2.height;
    const union = area1 + area2 - intersection;
    
    return intersection / union;
  }
}

// Export for use in other files
export { ShapeDetector, DetectionResult, Shape, BoundingBox, Point };

// Create detector instance
const detector = new ShapeDetector();

// UI Integration - connect to webpage
if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput') as HTMLInputElement;
    const canvas = document.getElementById('canvas') as HTMLCanvasElement;
    const ctx = canvas?.getContext('2d');
    
    if (fileInput) {
      fileInput.addEventListener('change', async (e) => {
        const file = (e.target as HTMLInputElement).files?.[0];
        if (!file || !ctx) return;
        
        const img = new Image();
        img.onload = async () => {
          // Set canvas to image size
          canvas.width = img.width;
          canvas.height = img.height;
          
          // Draw the image
          ctx.drawImage(img, 0, 0);
          
          // Get image data and detect shapes
          const imageData = ctx.getImageData(0, 0, img.width, img.height);
          const result = await detector.detectShapes(imageData);
          
          // Show the results
          displayResults(result, canvas, ctx);
        };
        img.src = URL.createObjectURL(file);
      });
    }
  });
}

/**
 * DISPLAY RESULTS: Draw boxes and labels on the image
 */
function displayResults(result: DetectionResult, canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D) {
  // Draw each detected shape
  result.shapes.forEach((shape) => {
    // Draw colored bounding box
    ctx.strokeStyle = getColorForShape(shape.type);
    ctx.lineWidth = 3;
    ctx.strokeRect(
      shape.boundingBox.x,
      shape.boundingBox.y,
      shape.boundingBox.width,
      shape.boundingBox.height
    );
    
    // Draw center point (red dot)
    ctx.fillStyle = 'red';
    ctx.beginPath();
    ctx.arc(shape.center.x, shape.center.y, 5, 0, 2 * Math.PI);
    ctx.fill();
    
    // Draw label with shape type and confidence
    ctx.fillStyle = getColorForShape(shape.type);
    ctx.font = 'bold 16px Arial';
    const label = `${shape.type} (${(shape.confidence * 100).toFixed(0)}%)`;
    ctx.fillText(label, shape.boundingBox.x, shape.boundingBox.y - 10);
  });
  
  // Print results to console
  console.log('=== Detection Results ===');
  console.log(`Shapes detected: ${result.shapes.length}`);
  console.log(`Processing time: ${result.processingTime.toFixed(2)}ms`);
  console.log(`Image size: ${result.imageSize.width}x${result.imageSize.height}`);
  console.log('Shapes:', result.shapes);
}

/**
 * GET COLOR: Different color for each shape type
 */
function getColorForShape(type: Shape['type']): string {
  const colors = {
    circle: '#00FF00',      // Green
    square: '#FF0000',      // Red
    rectangle: '#0000FF',   // Blue
    triangle: '#FFFF00',    // Yellow
    pentagon: '#FF00FF'     // Magenta/Pink
  };
  return colors[type];
}