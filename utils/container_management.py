"""Container management utilities for local vector databases."""
import subprocess
import os
from typing import Optional, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)

class ContainerManager:
    """Manage Podman containers for local vector databases."""
    
    @staticmethod
    def _run_command(command: list[str], timeout: int = 60) -> Tuple[bool, str]:
        """Run a shell command and return result.
        
        Args:
            command: Command to run as list of strings
            timeout: Command timeout in seconds (default: 60)
            
        Returns:
            Tuple of (success, output/error message)
        """
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            if result.returncode == 0:
                return True, result.stdout.strip()
            else:
                return False, result.stderr.strip()
        except subprocess.TimeoutExpired:
            return False, f"Command timed out after {timeout} seconds"
        except Exception as e:
            return False, str(e)
    
    @staticmethod
    def is_container_running(container_name: str) -> bool:
        """Check if a container is running.
        
        Args:
            container_name: Name of the container
            
        Returns:
            True if container is running, False otherwise
        """
        success, output = ContainerManager._run_command([
            "podman", "ps", "--filter", f"name={container_name}", "--format", "{{.Names}}"
        ])
        return success and container_name in output
    
    @staticmethod
    def start_milvus(
        container_name: str = "milvus-standalone",
        port: int = 19530,
        etcd_port: int = 2379,
        minio_port: int = 9000
    ) -> Tuple[bool, str]:
        """Start Milvus container using official Milvus script.
        
        Args:
            container_name: Name for the container (always milvus-standalone)
            port: Milvus port (always 19530)
            etcd_port: etcd port (not used, kept for compatibility)
            minio_port: MinIO port (not used, kept for compatibility)
            
        Returns:
            Tuple of (success, message)
        """
        try:
            import os
            
            # Get the script path
            script_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
            milvus_script = os.path.join(script_dir, "milvus_manager.sh")
            
            # Make script executable
            if os.path.exists(milvus_script):
                os.chmod(milvus_script, 0o755)
            
            # Check if already running
            if ContainerManager.is_container_running("milvus-standalone"):
                return True, f"✅ Milvus container is already running on port 19530"
            
            # Start Milvus using the script
            logger.info("Starting Milvus using official script...")
            success, output = ContainerManager._run_command([
                "bash", milvus_script, "start"
            ], timeout=120)
            
            if success:
                logger.info("Milvus started successfully")
                return True, f"✅ Milvus started successfully on port 19530\n⏳ Wait 10-15 seconds for initialization\n📝 Container name: milvus-standalone"
            else:
                logger.error(f"Failed to start Milvus: {output}")
                return False, f"❌ Failed to start Milvus:\n{output}\n\n💡 The script will auto-download if needed"
                
        except Exception as e:
            logger.error(f"Error starting Milvus: {e}")
            return False, f"❌ Error: {str(e)}"
    
    @staticmethod
    def start_elasticsearch(
        container_name: str = "elasticsearch-local",
        port: int = 9200,
        password: str = "changeme"
    ) -> Tuple[bool, str]:
        """Start Elasticsearch container.
        
        Args:
            container_name: Name for the container
            port: Elasticsearch port
            password: Password for elastic user
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Check if already running
            if ContainerManager.is_container_running(container_name):
                return True, f"Elasticsearch container '{container_name}' is already running"
            
            # Check if container exists but is stopped
            success, output = ContainerManager._run_command([
                "podman", "ps", "-a", "--filter", f"name={container_name}", "--format", "{{.Names}}"
            ])
            
            if success and container_name in output:
                # Container exists but is stopped, start it
                logger.info(f"Starting existing Elasticsearch container: {container_name}")
                success, output = ContainerManager._run_command([
                    "podman", "start", container_name
                ], timeout=60)
                
                if success:
                    return True, f"✅ Elasticsearch container restarted on port {port}\n⏳ Wait 5-10 seconds for initialization"
                else:
                    return False, f"Error starting existing container: {output}"
            
            # Create new container
            command = [
                "podman", "run", "-d",
                "--name", container_name,
                "-p", f"{port}:9200",
                "-p", "9300:9300",
                "-e", "discovery.type=single-node",
                "-e", f"ELASTIC_PASSWORD={password}",
                "-e", "xpack.security.enabled=false",
                "docker.elastic.co/elasticsearch/elasticsearch:8.11.0"
            ]
            
            success, output = ContainerManager._run_command(command, timeout=120)
            
            if success:
                logger.info(f"Started Elasticsearch container: {container_name}")
                return True, f"✅ Elasticsearch container started on port {port}\n⏳ Wait 5-10 seconds for initialization"
            else:
                logger.error(f"Failed to start Elasticsearch: {output}")
                if "unable to find image" in output.lower() or "manifest unknown" in output.lower():
                    return False, f"Error: Elasticsearch image not found. Pulling image...\nRun: podman pull docker.elastic.co/elasticsearch/elasticsearch:8.11.0"
                if "name is already in use" in output.lower():
                    return False, f"Error: Container name in use. Click '🗑️ Remove' first, then try again."
                return False, f"Error: {output}"
                
        except Exception as e:
            logger.error(f"Error starting Elasticsearch: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def start_mongodb(
        container_name: str = "mongodb-atlas-local",
        port: int = 27017,
        username: str = "admin",
        password: str = "password"
    ) -> Tuple[bool, str]:
        """Start MongoDB Atlas Local container (supports vector search).
        
        Args:
            container_name: Name for the container
            port: MongoDB port
            username: MongoDB username (not used by Atlas Local)
            password: MongoDB password (not used by Atlas Local)
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Check if already running
            if ContainerManager.is_container_running(container_name):
                return True, f"MongoDB Atlas Local container '{container_name}' is already running"
            
            # Check if container exists but is stopped
            success, output = ContainerManager._run_command([
                "podman", "ps", "-a", "--filter", f"name={container_name}", "--format", "{{.Names}}"
            ])
            
            if success and container_name in output:
                # Container exists but is stopped, start it
                logger.info(f"Starting existing MongoDB Atlas Local container: {container_name}")
                success, output = ContainerManager._run_command([
                    "podman", "start", container_name
                ], timeout=60)
                
                if success:
                    connection_string = f"mongodb://localhost:{port}/?directConnection=true"
                    return True, f"✅ MongoDB Atlas Local container restarted on port {port}\n⏳ Wait 5-10 seconds for initialization\n📝 Connection: {connection_string}"
                else:
                    return False, f"Error starting existing container: {output}"
            
            # Create new container using MongoDB Atlas Local (supports vector search)
            command = [
                "podman", "run", "-d",
                "--name", container_name,
                "-p", f"{port}:27017",
                "mongodb/mongodb-atlas-local"
            ]
            
            success, output = ContainerManager._run_command(command, timeout=120)
            
            if success:
                logger.info(f"Started MongoDB Atlas Local container: {container_name}")
                connection_string = f"mongodb://localhost:{port}/?directConnection=true"
                return True, f"✅ MongoDB container started on port {port}\n⏳ Wait 5-10 seconds for initialization\nConnection: {connection_string}"
                return True, f"✅ MongoDB Atlas Local container started on port {port}\n⏳ Wait 10-15 seconds for initialization\n📝 Connection: {connection_string}\n✨ Vector search enabled!"
            else:
                logger.error(f"Failed to start MongoDB Atlas Local: {output}")
                if "unable to find image" in output.lower() or "manifest unknown" in output.lower():
                    return False, f"Error: MongoDB Atlas Local image not found. Pulling image...\nRun: podman pull mongodb/mongodb-atlas-local"
                if "name is already in use" in output.lower():
                    return False, f"Error: Container name in use. Click '🗑️ Remove' first, then try again."
                return False, f"Error: {output}"
                
        except Exception as e:
            logger.error(f"Error starting MongoDB: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def stop_container(container_name: str) -> Tuple[bool, str]:
        """Stop a container.
        
        Args:
            container_name: Name of the container to stop
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Special handling for Milvus
            if container_name == "milvus-standalone":
                import os
                script_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
                milvus_script = os.path.join(script_dir, "milvus_manager.sh")
                
                if os.path.exists(milvus_script):
                    success, output = ContainerManager._run_command([
                        "bash", milvus_script, "stop"
                    ], timeout=60)
                    if success:
                        return True, f"✅ Stopped Milvus container"
                    else:
                        return False, f"Error stopping Milvus: {output}"
            
            if not ContainerManager.is_container_running(container_name):
                return True, f"Container '{container_name}' is not running"
            
            success, output = ContainerManager._run_command([
                "podman", "stop", container_name
            ])
            
            if success:
                logger.info(f"Stopped container: {container_name}")
                return True, f"✅ Stopped container: {container_name}"
            else:
                return False, f"Error: {output}"
                
        except Exception as e:
            logger.error(f"Error stopping container: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def remove_container(container_name: str) -> Tuple[bool, str]:
        """Remove a container.
        
        Args:
            container_name: Name of the container to remove
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Special handling for Milvus
            if container_name == "milvus-standalone":
                import os
                script_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
                milvus_script = os.path.join(script_dir, "milvus_manager.sh")
                
                if os.path.exists(milvus_script):
                    success, output = ContainerManager._run_command([
                        "bash", milvus_script, "delete"
                    ], timeout=60)
                    if success:
                        return True, f"✅ Deleted Milvus container"
                    else:
                        return False, f"Error deleting Milvus: {output}"
            
            # Stop first if running
            if ContainerManager.is_container_running(container_name):
                ContainerManager.stop_container(container_name)
            
            success, output = ContainerManager._run_command([
                "podman", "rm", container_name
            ])
            
            if success:
                logger.info(f"Removed container: {container_name}")
                return True, f"✅ Removed container: {container_name}"
            else:
                return False, f"Error: {output}"
                
        except Exception as e:
            logger.error(f"Error removing container: {e}")
            return False, f"Error: {str(e)}"
    
    @staticmethod
    def get_container_status(container_name: str) -> str:
        """Get container status.
        
        Args:
            container_name: Name of the container
            
        Returns:
            Status string
        """
        if ContainerManager.is_container_running(container_name):
            return "🟢 Running"
        else:
            # Check if container exists but is stopped
            success, output = ContainerManager._run_command([
                "podman", "ps", "-a", "--filter", f"name={container_name}", "--format", "{{.Names}}"
            ])
            if success and container_name in output:
                return "🔴 Stopped"
            else:
                return "⚪ Not Created"
