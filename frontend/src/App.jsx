import React, { Suspense, lazy, useState, useEffect } from "react";
import * as faceapi from "face-api.js";
import { 
  Container, 
  Box, 
  CircularProgress, 
  Typography 
} from "@mui/material";
import {
  BrowserRouter as Router,
  Route,
  Routes,
  useNavigate,
} from "react-router-dom";

// Lazy load components
const FaceAuthentication = lazy(() => import("./components/FaceAuthentication"));
const AuthenticatedProfile = lazy(() => import("./components/AuthenticatedProfile"));
const Header = lazy(() => import("./components/Header"));
const HomePage = lazy(() => import("./components/HomePage"));

function App() {
  const [authenticatedUser, setAuthenticatedUser] = useState(null);
  const [authenticationResult, setAuthenticationResult] = useState(null);
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [modelLoadProgress, setModelLoadProgress] = useState(0);
  const navigate = useNavigate();

  useEffect(() => {
    const loadModels = async () => {
      try {
        const MODEL_URL = "/models";
        
        // Track model loading progress
        const modelPromises = [
          faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL)
            .then(() => setModelLoadProgress(prev => Math.min(prev + 33, 100))),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL)
            .then(() => setModelLoadProgress(prev => Math.min(prev + 33, 100))),
          faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL)
            .then(() => setModelLoadProgress(prev => Math.min(prev + 34, 100)))
        ];

        await Promise.all(modelPromises);
        setModelsLoaded(true);
      } catch (error) {
        console.error("Error loading models:", error);
      }
    };

    loadModels();
  }, []);

  const handleAuthenticated = (match, result) => {
    if (match && match !== authenticatedUser) {
      setAuthenticatedUser(match);
      setAuthenticationResult(result);
      navigate("/profile");
    }
  };

  if (!modelsLoaded) {
    return (
      <Container maxWidth="lg">
        <Box
          sx={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            height: "100vh",
          }}
        >
          <CircularProgress 
            variant="determinate" 
            value={modelLoadProgress} 
            size={60} 
          />
          <Typography variant="h5" sx={{ mt: 3 }}>
            Loading face recognition models... {modelLoadProgress}%
          </Typography>
        </Box>
      </Container>
    );
  }

  return (
    <Container maxWidth="lg">
      <Box sx={{ my: 4 }}>
        <Suspense fallback={<CircularProgress />}>
          <Header />
          <Box sx={{ borderBottom: 1, borderColor: "divider", mb: 3 }}></Box>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route
              path="/authenticate"
              element={<FaceAuthentication onAuthenticated={handleAuthenticated} />}
            />
            <Route
              path="/profile"
              element={
                authenticatedUser && authenticationResult ? (
                  <AuthenticatedProfile
                    name={authenticatedUser}
                    image={authenticationResult.image}
                    number={authenticationResult.number}
                  />
                ) : (
                  <Typography variant="h5" sx={{ textAlign: "center", mt: 5 }}>
                    Unauthorized Access
                  </Typography>
                )
              }
            />
          </Routes>
        </Suspense>
      </Box>
    </Container>
  );
}

export default function AppWithRouter() {
  return (
    <Router>
      <App />
    </Router>
  );
}