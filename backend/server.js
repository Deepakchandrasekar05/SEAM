const express = require('express');
const multer = require('multer');
const cors = require('cors');
const path = require('path');
const fs = require('fs').promises;
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');
const winston = require('winston');
const https = require('https');
const http = require('http');
const dotenv = require('dotenv');
const faceapi = require('face-api.js');
const canvas = require('canvas');
const { Canvas, Image } = require('canvas');
const FaceRoutes = require('./faceRoutes'); // Assuming faceRoutes is another module
const ModelHandler = require('./modelHandler'); // Handles encryption/decryption

// Load environment variables
dotenv.config();

// Monkey patch for face-api.js
faceapi.env.monkeyPatch({ Canvas, Image });

class SecureModelServer {
  constructor() {
    this.app = express();
    this.modelHandler = new ModelHandler();
    this.logger = this.setupLogger();

    // Setup Multer for file uploads
    this.upload = multer({
      storage: multer.diskStorage({
        destination: async (req, file, cb) => {
          const uploadPath = path.join(__dirname, 'models/encrypted');
          await fs.mkdir(uploadPath, { recursive: true });
          cb(null, uploadPath);
        },
        filename: (req, file, cb) => {
          cb(null, `encrypted_${file.originalname}`);
        }
      }),
      limits: { fileSize: 100 * 1024 * 1024, files: 10 } // Max 100MB, max 10 files
    });

    this.setupMiddleware();
    this.setupRoutes();
  }

  setupLogger() {
    return winston.createLogger({
      level: 'info',
      format: winston.format.combine(
        winston.format.timestamp(),
        winston.format.printf(({ timestamp, level, message }) => `${timestamp} [${level}] ${message}`)
      ),
      transports: [
        new winston.transports.Console(),
        new winston.transports.File({ filename: 'server.log' })
      ]
    });
  }

  setupMiddleware() {
    // Apply security middleware
    this.app.use(helmet());

    // Rate limiting
    this.app.use(rateLimit({
      windowMs: 15 * 60 * 1000, // 15 minutes
      max: 100,
      standardHeaders: true,
      legacyHeaders: false
    }));

    // Enable CORS
    this.app.use(cors({
      origin: [
        'http://localhost:3000',
        'http://localhost:5173',
         'https://seamv1.web.app',
         'https://seamv1.web.app/',
         'https://subtle-rabanadas-7cadec.netlify.app'
      ],
      methods: ['GET', 'POST'],
      allowedHeaders: ['Content-Type', 'Authorization'],
      credentials: true
    }));

    // Enable JSON parsing
    this.app.use(express.json({ limit: '10mb' }));
  }

  setupRoutes() {
    // Health and readiness routes
    this.app.get('/health', (req, res) => res.status(200).json({
      status: 'very healthy!',
      uptime: process.uptime(),
      timestamp: new Date().toISOString(),
      memoryUsage: process.memoryUsage()
    }));

    this.app.get('/readiness', async (req, res) => {
      try {
        await fs.access(path.join(__dirname, 'models/encrypted'));
        res.status(200).json({ status: 'ready', timestamp: new Date().toISOString() });
      } catch {
        res.status(500).json({ status: 'not ready' });
      }
    });

    // Model upload
    this.app.post('/upload-model', this.upload.array('models'), async (req, res) => {
      try {
        if (!req.files || req.files.length === 0) {
          this.logger.warn('No files uploaded');
          return res.status(400).json({ error: 'No files uploaded' });
        }

        const uploadedFiles = await Promise.all(req.files.map(async (file) => {
          const fileBuffer = await fs.readFile(file.path);
          const encryptedBuffer = this.modelHandler.encrypt(fileBuffer);
          const encryptedPath = path.join(__dirname, 'models/encrypted', file.originalname);
          await fs.writeFile(encryptedPath, encryptedBuffer);
          await fs.unlink(file.path); // Delete original file
          return { originalName: file.originalname };
        }));

        res.json({ message: 'Models uploaded successfully', files: uploadedFiles });
      } catch (error) {
        this.logger.error('Upload error', { message: error.message });
        res.status(500).json({ error: 'Upload failed', details: error.message });
      }
    });

    // Serve models (decrypted)
    this.app.get('/models/:modelName', async (req, res) => {
      try {
        const modelName = req.params.modelName;
        const encryptedModelName = `encrypted_${modelName}`;
        const encryptedPath = path.join(__dirname, 'models/encrypted', encryptedModelName);

        if (await this.modelHandler.fileExists(encryptedPath)) {
          const encryptedBuffer = await fs.readFile(encryptedPath);
          const decryptedBuffer = this.modelHandler.decrypt(encryptedBuffer);
          res.setHeader('Content-Type', modelName.endsWith('.json') ? 'application/json' : 'application/octet-stream');
          res.setHeader('Content-Disposition', `attachment; filename="${modelName}"`);
          res.send(decryptedBuffer);
        } else {
          res.status(404).json({ error: 'Model not found' });
        }
      } catch (error) {
        this.logger.error('Model serve error', { message: error.message });
        res.status(500).json({ error: 'Failed to serve model', details: error.message });
      }
    });

    // Add face routes
    const faceRoutes = new FaceRoutes(this.logger);
    this.app.use('/api/face', faceRoutes.getRouter());

    // Catch-all error handler
    this.app.use((err, req, res, next) => {
      this.logger.error('Internal Server Error', { message: err.message });
      res.status(500).json({ error: 'Internal Server Error', message: err.message });
    });
  }

  async computeDescriptorsOnStartup() {
    try {
        const modelsPath = path.join(__dirname, 'models');
        await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelsPath);
        await faceapi.nets.faceLandmark68Net.loadFromDisk(modelsPath);
        await faceapi.nets.faceRecognitionNet.loadFromDisk(modelsPath);

        const datasetPath = path.join(__dirname, 'dataset', 'names.json');
        const descriptorsPath = path.join(__dirname, 'dataset', 'face-descriptors.json');
        const datasetContent = await fs.readFile(datasetPath, 'utf8');
        const dataset = JSON.parse(datasetContent);

        // Read existing descriptors
        let existingDescriptors = [];
        try {
            const existingDescriptorsContent = await fs.readFile(descriptorsPath, 'utf8');
            existingDescriptors = JSON.parse(existingDescriptorsContent);
        } catch (error) {
            // If the file doesn't exist or can't be read, proceed with an empty array
            this.logger.warn('No existing descriptors found, starting fresh.');
        }

        this.logger.info('Starting face descriptor computation for all images...');

        const processedDataset = await Promise.all(
            dataset.map(async (item) => {
                // Check if the descriptor for the current image already exists
                const existingDescriptor = existingDescriptors.find(descriptor => descriptor.image === item.image);

                if (existingDescriptor) {
                    // If descriptor exists, log that it's already created
                    this.logger.info(`Descriptor for image ${item.image} already exists.`);
                    return existingDescriptor; // Return the existing descriptor
                }

                try {
                    const img = await canvas.loadImage(item.image);
                    const detections = await faceapi
                        .detectSingleFace(img)
                        .withFaceLandmarks()
                        .withFaceDescriptor();

                    if (detections) {
                        const newDescriptor = {
                            name: item.name,
                            image: item.image,
                            number: item.number,
                            descriptor: Array.from(detections.descriptor),
                        };
                        this.logger.info(`Created descriptor for image ${item.image}`);
                        return newDescriptor;
                    } else {
                        this.logger.warn(`No face detected in image: ${item.image}`);
                        return null;
                    }
                } catch (error) {
                    this.logger.error(`Error processing image ${item.image}: ${error.message}`);
                    return null;
                }
            })
        );

        const validDescriptors = processedDataset.filter(Boolean);
        if (validDescriptors.length > 0) {
            // If there are new descriptors, append them to the existing ones
            const updatedDescriptors = [...existingDescriptors, ...validDescriptors];
            await fs.writeFile(descriptorsPath, JSON.stringify(updatedDescriptors, null, 2));
            this.logger.info('Face descriptor computation completed', {
                descriptorsCount: validDescriptors.length,
            });
        } else {
            this.logger.info('No new descriptors created.');
        }

    } catch (error) {
        this.logger.error('Failed to compute face descriptors', { message: error.message });
    }
}

  
  async start(port = process.env.PORT || 3000) {
    try {
      // Create directories if they don't exist
      const encryptedDir = path.join(__dirname, 'models/encrypted');
      await fs.mkdir(encryptedDir, { recursive: true });
  
      // Precompute face descriptors
      await this.computeDescriptorsOnStartup();
  
      // Start the server
      this.logger.info('Starting server...');
      http.createServer(this.app).listen(port, () => {
        this.logger.info(`Server is running on port ${port}`);
      });
    } catch (error) {
      this.logger.error('Error starting the server', { message: error.message });
      process.exit(1);
    }
  }
}

// Start the server
const server = new SecureModelServer();
server.start();
