import React, { useState, useEffect, useRef } from "react";
import * as faceapi from "face-api.js";
import { Box, Button, Typography } from "@mui/material";
import CameraAltIcon from "@mui/icons-material/CameraAlt";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import RemoveRedEyeIcon from "@mui/icons-material/RemoveRedEye";
import LightModeIcon from "@mui/icons-material/LightMode";
import WarningIcon from "@mui/icons-material/Warning";
import ReactWebcam from "react-webcam";
import { CircularProgress } from "@mui/material";
import AuthenticatedProfile from "./AuthenticatedProfile";
import VisibilityOffIcon from "@mui/icons-material/VisibilityOff";

const FaceAuthentication = ({ onAuthenticated }) => {
  const [isAuthenticating, setIsAuthenticating] = useState(false);
  const [match, setMatch] = useState(null);
  const [cameraError, setCameraError] = useState(null);
  const [facesStatus, setFacesStatus] = useState("no-face");

  const [instructions, setInstructions] = useState({
    camera: false,
    lighting: false,
  });

  const webcamRef = useRef(null);

  useEffect(() => {
    const checkCameraAccess = async () => {
      try {
        await navigator.mediaDevices.getUserMedia({ video: true });
        setCameraError(null); 
      } catch (err) {
        setCameraError(
          "Camera access denied. Please allow access to your camera."
        );
      }
    };
    checkCameraAccess();
  }, []);

  const handleFaceDetection = async () => {
    const videoElement = webcamRef.current?.video;
    if (!videoElement) return;

    const detections = await faceapi
      .detectAllFaces(videoElement)
      .withFaceLandmarks();

    if (detections.length === 0) {
      setFacesStatus("no-face");
    } else if (detections.length === 1) {
      setFacesStatus("one-face");
    } else {
      setFacesStatus("multiple-faces");
    }
  };

  useEffect(() => {
    const intervalId = setInterval(() => {
      handleFaceDetection();
    }, 500);

    return () => clearInterval(intervalId);
  }, []);

  const handleAuthenticate = async () => {
    try {
      const imageSrc = webcamRef.current.getScreenshot();
      const img = new Image();
      img.src = imageSrc;
      img.onload = async () => {
        const detections = await faceapi
          .detectSingleFace(img)
          .withFaceLandmarks()
          .withFaceDescriptor();
  
        if (detections) {
          //const response = await fetch('https://sihseam2024mainbackend.azurewebsites.net/api/face/match-face', {
          const response = await fetch('http://localhost:3000/api/face/match-face', {

            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({ 
              descriptor: Array.from(detections.descriptor) 
            })
          });
  
          const result = await response.json();
          console.log('Full authentication result:', result);
  
          if (result.matched) {
            // Ensure base64 image has correct prefix
            const base64Image = result.image.startsWith('data:image') 
              ? result.image 
              : `data:image/jpeg;base64,${result.image}`;
  
            // Explicitly log the details before setting state
            console.log('Setting match:', {
              name: result.name,
              image: base64Image,
              number: result.number
            });
  
            setMatch({
              name: result.name,
              image: base64Image,
              number: result.number
            });
  
            onAuthenticated(result.name, {
              name: result.name,
              image: base64Image,
              number: result.number
            });
          } else {
            alert('No matching face found');
          }
        }
      };
    } catch (error) {
      console.error('Authentication error:', error);
    }
  };


  return (
    <Box
      sx={{
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
        minHeight: "100vh", // Ensure the content fits within the viewport
        backgroundColor: "#ffffff", // Set background color to white
        flexDirection: "column",
        gap: 1, // Adjusted gap for better spacing
        padding: "10px", // Add padding to make sure content is spaced well
      }}
    >
      <Box
        sx={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          p: 5,
          borderRadius: "25px",
          backgroundColor: "#FAFAF5",
          boxShadow: 6,
          border: "2px solid lightgrey", // Thicker grey border
          width: "100%",
          maxWidth: "420px", // Makes the box more centered and responsive
          flex: 1, // Allow the content to fill the available space
          overflow: "hidden", // Prevent scrolling
        }}
      >
        {cameraError && (
          <Box
            sx={{
              padding: "10px",
              backgroundColor: "#ffebee",
              borderRadius: "8px",
              color: "red",
              marginBottom: "15px",
              textAlign: "center",
            }}
          >
            <Typography variant="body2">{cameraError}</Typography>
          </Box>
        )}

        {/* Only show webcam box if camera is accessible */}
        {!cameraError && (
          <Box
            sx={{
              position: "relative",
              width: "100%",
              height: "300px", // Set a fixed height for the webcam preview
              backgroundColor: "white",
              borderRadius: "18px",
              overflow: "hidden",
              boxShadow: 3,
              mb: 3, // Adjusted margin for spacing
            }}
          >
            <ReactWebcam
              ref={webcamRef}
              audio={false}
              screenshotFormat="image/jpeg"
              videoConstraints={{
                facingMode: "user",
              }}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover", // Ensures webcam fills the container
              }}
            />

            {/* Visual Border for Alignment */}
            <Box
              sx={{
                position: "absolute",
                top: "15%",
                left: "20%",
                right: "20%",
                bottom: "25%",
                border: "2px dashed #00C853", // Dashed border for alignment
                borderRadius: "12px",
                boxSizing: "border-box",
                display: "flex",
                justifyContent: "center",
                alignItems: "center",
                pointerEvents: "none", // Prevent interaction with the border
              }}
            ></Box>
          </Box>
        )}

        {/* Authentication Button */}
        <Button
          variant="contained"
          color="success"
          onClick={handleAuthenticate}
          disabled={
            isAuthenticating ||
            cameraError ||
            facesStatus !== "one-face" 
          }
          startIcon={<CameraAltIcon />}
          sx={{
            borderRadius: "12px",
            width: "100%", // Takes up full width of the container
            maxWidth: "420px", // Limits the maximum width
            textTransform: "none",
            fontSize: "16px", // More readable font size
          }}
        >
          {isAuthenticating ? "Authenticating..." : "Authenticate"}
        </Button>

        {/* Parent container to hold both status boxes side by side */}
        <Box
          sx={{
            mt: 3,
            display: "flex",
            flexDirection: "row", // Arrange children in a row (side by side)
            alignItems: "center", // Align items vertically centered
            gap: 2, // Add spacing between the boxes
            width: "100%", // Ensure boxes don't shrink if there is enough space
            justifyContent: "space-evenly", // Spread them evenly across the available space
          }}
        >
          {/* Faces Detection Status */}
          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 1,
              border: "2px solid", // Add border
              borderColor:
                facesStatus === "no-face"
                  ? "red"
                  : facesStatus === "multiple-faces"
                  ? "orange"
                  : "#00e500", // Dynamic border color based on facesStatus
              borderRadius: "8px", // Rounded corners
              padding: "8px", // Padding inside the box
              backgroundColor: "rgba(0, 0, 0, 0.1)", // Transparent background
              transition: "border-color 0.3s ease", // Smooth transition for color change
              flex: 1, // Makes the boxes responsive and evenly distributed
            }}
          >
            {facesStatus === "no-face" && (
              <Box sx={{ color: "red", display: "flex", alignItems: "center" }}>
                <WarningIcon sx={{ mr: 1 }} />
                <Typography variant="body2">No face detected</Typography>
              </Box>
            )}
            {facesStatus === "multiple-faces" && (
              <Box
                sx={{ color: "orange", display: "flex", alignItems: "center" }}
              >
                <WarningIcon sx={{ mr: 1 }} />
                <Typography variant="body2">Multiple faces detected</Typography>
              </Box>
            )}
            {facesStatus === "one-face" && (
              <Box
                sx={{ color: "#00b200", display: "flex", alignItems: "center" }}
              >
                <CheckCircleIcon sx={{ mr: 1 }} />
                <Typography variant="body2">Ready to Authenticate</Typography>
              </Box>
            )}
          </Box>

          {/* Face Matcher Loading Status */}
          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 1,
              border: "2px solid", // Add border
              borderColor: 1 ? "#00e500" : "orange", // Dynamic border color
              borderRadius: "8px", // Rounded corners
              padding: "8px", // Add some padding inside the border box
              backgroundColor: "rgba(0, 0, 0, 0.1)", // Transparent background
              transition: "border-color 0.3s ease", // Smooth transition for color change
              flex: 1, // Makes the boxes responsive and evenly distributed
            }}
          >
            {!1 && (
              <Box
                sx={{
                  color: "orange",
                  display: "flex",
                  alignItems: "center",
                }}
              >
                <CircularProgress size={20} sx={{ mr: 1 }} />
                <Typography variant="body2">Loading face matcher...</Typography>
              </Box>
            )}
            {1 && (
              <Box
                sx={{
                  color: "#00b200",
                  display: "flex",
                  alignItems: "center",
                }}
              >
                <CheckCircleIcon sx={{ mr: 1 }} />
                <Typography variant="body2">Face matcher is ready</Typography>
              </Box>
            )}
          </Box>
        </Box>

        {/* Instructional Section */}
        <Box sx={{ mt: 4, width: "100%" }}>
          <Typography variant="h6" sx={{ mb: 2, textAlign: "start" }}>
            Follow these instructions:
          </Typography>
          <Box
            sx={{
              display: "flex",
              flexDirection: "column", // Stack icons and texts vertically
              alignItems: "flex-start", // Align items to the start (left)
              gap: 1, // Reduced gap to make instructions closer together
            }}
          >
            <Box
              sx={{
                display: "flex",
                flexDirection: "row", // Align icon and text horizontally
                alignItems: "center", // Align icon and text vertically centered
                color: instructions.camera ? "green" : "green",
                mb: 1, // Reduced margin at the bottom to make it closer
              }}
            >
              <RemoveRedEyeIcon
                sx={{ color: instructions.camera ? "green" : "green" }}
              />
              <Typography variant="body5" sx={{ ml: 2 }}>
                Look directly at your camera and stay still
              </Typography>
            </Box>

            {/* New instruction for alignment */}
            <Box
              sx={{
                display: "flex",
                flexDirection: "row", // Align icon and text horizontally
                alignItems: "center", // Align icon and text vertically centered
                color: instructions.camera ? "green" : "green",
                mb: 1, // Reduced margin
              }}
            >
              <CheckCircleIcon
                sx={{ color: instructions.camera ? "green" : "green" }}
              />
              <Typography variant="body5" sx={{ ml: 2 }}>
                Position your face within the green frame
              </Typography>
            </Box>

            <Box
              sx={{
                display: "flex",
                flexDirection: "row", // Align icon and text horizontally
                alignItems: "center", // Align icon and text vertically centered
                color: instructions.lighting ? "green" : "green",
                mb: 1, // Reduced margin
              }}
            >
              <LightModeIcon
                sx={{ color: instructions.lighting ? "green" : "green" }}
              />
              <Typography variant="body5" sx={{ ml: 2 }}>
                Ensure good lighting on your face
              </Typography>
            </Box>
            <Box
              sx={{
                display: "flex",
                flexDirection: "row", // Align icon and text horizontally
                alignItems: "center", // Align icon and text vertically centered
                color: instructions.lighting ? "green" : "green",
                mb: 1, // Reduced margin
              }}
            >
              <VisibilityOffIcon
                sx={{ color: instructions.lighting ? "green" : "green" }}
              />
              <Typography variant="body5" sx={{ ml: 2 }}>
                Remove any face coverings, eyeglasses and masks
              </Typography>
            </Box>
          </Box>
        </Box>
      </Box>

      {match && (
        <AuthenticatedProfile
          name={match.name}
          image={match.image}
          number={match.number}
        />
      )}
    </Box>
  );
};

export default FaceAuthentication;
