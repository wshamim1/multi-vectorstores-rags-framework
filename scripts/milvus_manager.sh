#!/bin/bash

# Milvus Manager Script
# This script manages Milvus standalone using direct container commands (no sudo required)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MILVUS_DATA_DIR="$SCRIPT_DIR/volumes/milvus"

# Detect container runtime
get_container_cmd() {
    if command -v podman &> /dev/null; then
        if podman ps &> /dev/null 2>&1; then
            echo "podman"
            return 0
        fi
    fi
    
    if command -v docker &> /dev/null; then
        if docker ps &> /dev/null 2>&1; then
            echo "docker"
            return 0
        fi
    fi
    
    echo "❌ Error: Neither podman nor docker is available without sudo" >&2
    echo "💡 Please configure rootless podman or add your user to the docker group:" >&2
    echo "   For Podman: Already rootless by default" >&2
    echo "   For Docker: sudo usermod -aG docker $USER && newgrp docker" >&2
    return 1
}

CONTAINER_CMD=$(get_container_cmd)
if [ $? -ne 0 ]; then
    exit 1
fi

# Create data directories
setup_directories() {
    mkdir -p "$MILVUS_DATA_DIR/etcd"
    mkdir -p "$MILVUS_DATA_DIR/minio"
    mkdir -p "$MILVUS_DATA_DIR/milvus"
}

# Start Milvus standalone (single container with embedded etcd and minio)
start_milvus() {
    echo "Starting Milvus standalone..."
    setup_directories
    
    # Check if already running
    if $CONTAINER_CMD ps --filter "name=milvus-standalone" --format "{{.Names}}" 2>/dev/null | grep -q "milvus-standalone"; then
        echo "✅ Milvus is already running"
        return 0
    fi
    
    # Remove stopped container if exists
    if $CONTAINER_CMD ps -a --filter "name=milvus-standalone" --format "{{.Names}}" 2>/dev/null | grep -q "milvus-standalone"; then
        echo "Removing stopped container..."
        $CONTAINER_CMD rm milvus-standalone
    fi
    
    # Start Milvus standalone container
    $CONTAINER_CMD run -d \
        --name milvus-standalone \
        -p 19530:19530 \
        -p 9091:9091 \
        -v "$MILVUS_DATA_DIR/milvus:/var/lib/milvus" \
        -v "$MILVUS_DATA_DIR/etcd:/etcd" \
        -v "$MILVUS_DATA_DIR/minio:/minio" \
        -e ETCD_USE_EMBED=true \
        -e COMMON_STORAGETYPE=local \
        milvusdb/milvus:v2.3.3 \
        milvus run standalone
    
    if [ $? -eq 0 ]; then
        echo "✅ Milvus started successfully on port 19530"
        echo "⏳ Wait 10-15 seconds for initialization"
        return 0
    else
        echo "❌ Failed to start Milvus"
        return 1
    fi
}

# Stop Milvus
stop_milvus() {
    echo "Stopping Milvus standalone..."
    
    if $CONTAINER_CMD ps --filter "name=milvus-standalone" --format "{{.Names}}" 2>/dev/null | grep -q "milvus-standalone"; then
        $CONTAINER_CMD stop milvus-standalone
        echo "✅ Milvus stopped"
        return 0
    else
        echo "⚪ Milvus is not running"
        return 0
    fi
}

# Delete Milvus (stop and remove container and data)
delete_milvus() {
    echo "Deleting Milvus standalone (this will remove all data)..."
    
    # Stop if running
    if $CONTAINER_CMD ps --filter "name=milvus-standalone" --format "{{.Names}}" 2>/dev/null | grep -q "milvus-standalone"; then
        $CONTAINER_CMD stop milvus-standalone
    fi
    
    # Remove container
    if $CONTAINER_CMD ps -a --filter "name=milvus-standalone" --format "{{.Names}}" 2>/dev/null | grep -q "milvus-standalone"; then
        $CONTAINER_CMD rm milvus-standalone
        echo "Container removed"
    fi
    
    # Remove data
    if [ -d "$MILVUS_DATA_DIR" ]; then
        rm -rf "$MILVUS_DATA_DIR"
        echo "Data directory removed"
    fi
    
    echo "✅ Milvus deleted successfully"
    return 0
}

# Check status
status_milvus() {
    echo "Checking Milvus status..."
    
    CONTAINER_STATUS=$($CONTAINER_CMD ps --filter "name=milvus-standalone" --format "{{.Status}}" 2>/dev/null)
    
    if [ -n "$CONTAINER_STATUS" ]; then
        echo "✅ Milvus is running: $CONTAINER_STATUS"
        return 0
    else
        echo "⚪ Milvus is not running"
        return 1
    fi
}

# Main command handler
case "$1" in
    start)
        start_milvus
        ;;
    stop)
        stop_milvus
        ;;
    delete)
        delete_milvus
        ;;
    status)
        status_milvus
        ;;
    restart)
        stop_milvus
        sleep 2
        start_milvus
        ;;
    *)
        echo "Usage: $0 {start|stop|delete|status|restart}"
        echo ""
        echo "Commands:"
        echo "  start   - Start Milvus standalone"
        echo "  stop    - Stop Milvus standalone"
        echo "  delete  - Stop and remove all Milvus data"
        echo "  status  - Check Milvus container status"
        echo "  restart - Restart Milvus"
        exit 1
        ;;
esac

exit $?