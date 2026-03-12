import React from "react";
import { Box, Typography, useMediaQuery, useTheme } from "@mui/material";

const Header = () => {
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down('sm'));

  return (
    <Box sx={{
      mb: 2,
      textAlign: "center",
      width: "100%",
      px: isMobile ? 1 : 0 // Add horizontal padding on mobile
    }}>
      <Box
        sx={{
          display: "flex",
          justifyContent: "center",
          alignItems: "center",
          gap: isMobile ? 2 : 20, // Reduced gap on mobile
          flexWrap: "wrap",
          mb: 1,
        }}
      >
        {[
          "/assets/logos/logo1.png",
          "/assets/logos/logo2.png",
          "/assets/logos/logo3.png"
        ].map((logo, index) => (
          <img
            key={index}
            src={logo}
            alt={`Logo ${index + 1}`}
            style={{
              height: isMobile ? "50px" : "80px",
              maxWidth: "90%",
              objectFit: "contain"
            }}
          />
        ))}
      </Box>
      <Typography
        variant="h6"
        component="h1"
        sx={{
          fontWeight: 600,
          fontSize: isMobile ? "1rem" : "1.25rem",
          lineHeight: 1.4,
          px: isMobile ? 2 : 0 // Add horizontal padding on mobile
        }}
      >
        Secure Encryption and Authentication System
      </Typography>
    </Box>
  );
};

export default Header;