const express = require('express');
const faceapi = require('face-api.js');
const canvas = require('canvas');
const { Canvas, Image } = require('canvas');
const fs = require('fs').promises;
const path = require('path');

// Configure face-api.js to use canvas
faceapi.env.monkeyPatch({ Canvas, Image });

class FaceRoutes {
  constructor(logger) {
    this.router = express.Router();
    this.logger = logger;
    this.initRoutes();
  }

  async loadModels() {
    try {
      const modelsPath = path.join(__dirname, 'models');
      await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelsPath);
      await faceapi.nets.faceLandmark68Net.loadFromDisk(modelsPath);
      await faceapi.nets.faceRecognitionNet.loadFromDisk(modelsPath);
      return true;
    } catch (error) {
      this.logger.error('Error loading face recognition models', { message: error.message });
      return false;
    }
  }

  initRoutes() {
    // Route for face matching
    this.router.post('/match-face', async (req, res) => {
      try {
        const modelsLoaded = await this.loadModels();
        if (!modelsLoaded) {
          return res.status(500).json({ error: 'Face recognition models failed to load' });
        }
    
        const { descriptor } = req.body;
        if (!descriptor || !Array.isArray(descriptor)) {
          return res.status(400).json({ error: 'Invalid face descriptor' });
        }
    
        const descriptorsPath = path.join(__dirname, 'dataset', 'face-descriptors.json');
        const descriptorsData = await fs.readFile(descriptorsPath, 'utf8');
        const registeredFaces = JSON.parse(descriptorsData);
    
        const labeledDescriptors = registeredFaces.map(
          (face) => new faceapi.LabeledFaceDescriptors(face.name, [new Float32Array(face.descriptor)])
        );
    
        const faceMatcher = new faceapi.FaceMatcher(labeledDescriptors, 0.45);
        const bestMatch = faceMatcher.findBestMatch(new Float32Array(descriptor));
    
        const matchedFace = registeredFaces.find(
          (face) => face.name.trim().toLowerCase() === bestMatch.label.trim().toLowerCase()
        );
    
        if (matchedFace) {
          // Read image and encode it as base64
          const imagePath = path.join(__dirname, matchedFace.image);
          const imageBuffer = await fs.readFile(imagePath);
          const base64Image = imageBuffer.toString('base64');
          
          // Send back the image as base64
          res.json({
            matched: true,
            name: matchedFace.name,
            number: matchedFace.number,
            image: `data:image/jpeg;base64,${base64Image}`  // Embed base64 image
          });
        } else {
          res.json({ matched: false });
        }
      } catch (error) {
        this.logger.error('Face matching error', { message: error.message });
        res.status(500).json({ error: 'Face matching failed' });
      }
    });
    // Route to pre-compute and store face descriptors
    this.router.post('/compute-descriptors', async (req, res) => {
      try {
        const modelsLoaded = await this.loadModels();
        if (!modelsLoaded) {
          return res.status(500).json({ error: 'Face recognition models failed to load' });
        }

        const datasetPath = path.join(__dirname, 'dataset', 'names.json');
        const namesData = await fs.readFile(datasetPath, 'utf8');
        const dataset = JSON.parse(namesData);

        const descriptorsPath = path.join(__dirname, 'dataset', 'face-descriptors.json');
        const processedDataset = await Promise.all(
          dataset.map(async (item) => {
            try {
              const img = await canvas.loadImage(item.image);
              const detections = await faceapi
                .detectSingleFace(img)
                .withFaceLandmarks()
                .withFaceDescriptor();

              if (detections) {
                return {
                  name: item.name,
                  image: item.image,
                  number: item.number,
                  descriptor: Array.from(detections.descriptor)
                };
              }
            } catch (error) {
              this.logger.warn(`Failed to process image ${item.image}`, { message: error.message });
              return null;
            }
          })
        );

        const filteredDataset = processedDataset.filter(Boolean);

        await fs.writeFile(
          descriptorsPath,
          JSON.stringify(filteredDataset, null, 2)
        );

        res.json({
          message: 'Descriptors generated successfully',
          descriptorsCount: filteredDataset.length
        });
      } catch (error) {
        this.logger.error('Descriptor generation error', { message: error.message });
        res.status(500).json({ error: 'Failed to generate descriptors' });
      }
    });
  }

  getRouter() {
    return this.router;
  }
}

module.exports = FaceRoutes;
