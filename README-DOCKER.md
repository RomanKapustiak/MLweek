# Docker Setup for Frontend App

This guide explains how to build and run your Next.js frontend application using Docker.

## Prerequisites

- Docker installed on your system
- Docker Compose installed on your system

## Quick Start

### Using Docker Compose (Recommended)

1. **Build and start the container:**
   ```bash
   docker-compose up --build
   ```

2. **Access the application:**
   Open your browser and navigate to `http://localhost:3000`

3. **Stop the container:**
   ```bash
   docker-compose down
   ```

### Using Docker CLI

1. **Build the Docker image:**
   ```bash
   docker build -t music-frontend ./frontend
   ```

2. **Run the container:**
   ```bash
   docker run -p 3000:3000 --name music-frontend music-frontend
   ```

3. **Access the application:**
   Open your browser and navigate to `http://localhost:3000`

4. **Stop the container:**
   ```bash
   docker stop music-frontend
   docker rm music-frontend
   ```

## Files Created

- **`frontend/Dockerfile`** - Multi-stage Docker build configuration for optimized production builds
- **`docker-compose.yml`** - Orchestration configuration for running the frontend service
- **`frontend/.dockerignore`** - Files to exclude from Docker build context
- **`frontend/next.config.ts`** - Updated with standalone output mode for Docker

## Docker Configuration Details

### Dockerfile Features
- **Multi-stage build** - Reduces final image size
- **Node.js 20 Alpine** - Lightweight base image
- **Non-root user** - Enhanced security
- **Standalone output** - Optimized for Docker deployment

### Environment Variables
The application runs in production mode by default when using Docker. You can modify environment variables in `docker-compose.yml` if needed.

## Troubleshooting

**Port already in use:**
If port 3000 is already in use, modify the port mapping in `docker-compose.yml`:
```yaml
ports:
  - "3001:3000"  # Change 3001 to any available port
```

**Build errors:**
Make sure all dependencies are properly defined in `package.json` and run:
```bash
docker-compose build --no-cache
```
