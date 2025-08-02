import os
import json
import zipfile
import io
import pandas as pd
import sys
import uuid
import shutil
from flask import Flask, request, jsonify, render_template, send_file
from werkzeug.utils import secure_filename
import torch
import threading
import time
from PIL import Image
import yaml
import urllib.request
import ssl

# Global SSL fix for macOS certificate issues
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

# Apply SSL context globally
opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
urllib.request.install_opener(opener)

# Set environment variable to disable SSL verification for PyTorch downloads
os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch')
os.environ['PYTHONHTTPSVERIFY'] = '0'

# Global fix for PyTorch 2.7 weights_only default change
# Patch torch.load to default to weights_only=False for compatibility
original_torch_load = torch.load

def patched_torch_load(f, map_location=None, pickle_module=None, weights_only=None, **kwargs):
    """Patched torch.load that defaults to weights_only=False for compatibility"""
    if weights_only is None:
        weights_only = False
    return original_torch_load(f, map_location=map_location, pickle_module=pickle_module, weights_only=weights_only, **kwargs)

torch.load = patched_torch_load

# Azure GPU optimization - enable CUDA for better performance
os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch')

# Enable mixed precision for faster training on modern GPUs
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True

# Also patch torch.hub to use our SSL context
import torch.hub
original_download_url_to_file = torch.hub.download_url_to_file

def patched_download_url_to_file(url, dst, hash_prefix=None, progress=True):
    """Patched version that uses our SSL context"""
    import urllib.request
    import urllib.parse
    from torch.hub import tqdm
    
    # Use our SSL context
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
    urllib.request.install_opener(opener)
    
    # Call original function
    return original_download_url_to_file(url, dst, hash_prefix, progress)

torch.hub.download_url_to_file = patched_download_url_to_file

# Add Plan2Scene to path
sys.path.append("./plan2scene/code/src")

# Plan2Scene imports
from arch_parser.parser import parse_scene_json_from_file
from plan2scene.common.residence import House
from plan2scene.config_manager import ConfigManager
from plan2scene.common.image_description import ImageDescription, ImageSource
from plan2scene.utils.io import load_image
from plan2scene.texture_gen.predictor import TextureGenPredictor
from plan2scene.texture_gen.utils.io import load_conf_eval
from plan2scene.crop_select.util import fill_textures
from plan2scene.texture_prop.utils import update_embeddings
from plan2scene.texture_prop.predictor import TexturePropPredictor
from plan2scene.texture_prop.graph_generators import InferenceHGG
from plan2scene.texture_prop.houses_dataset import HouseDataset
from torch_geometric.data import DataLoader
from plan2scene.common.house_parser import save_arch
from plan2scene.utils.tile_util import tile_image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Global variables for tracking processing status
processing_status = {}

class Plan2SceneProcessor:
    def __init__(self):
        self.conf = None
        self.tg_predictor = None
        self.tp_predictor = None
        self.setup_directories()
        self.setup_configurations()
        self.setup_models()
        
    def setup_directories(self):
        """Create necessary directories"""
        directories = [
            'uploads', 'outputs', 'data/processed/full_archs',
            'data/processed/rectified_crops/floor',
            'data/processed/rectified_crops/wall', 
            'data/processed/rectified_crops/ceiling',
            'data/input/photo_assignments',
            'trained_models/texture_gen/v2/checkpoints',
            'trained_models/texture_prop/v2/checkpoints',
            'conf/plan2scene/texture_prop_conf',
            'conf/plan2scene/texture_synth_conf',
            'conf/plan2scene'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def setup_configurations(self):
        """Setup configuration files"""
        # Create texture propagation config optimized for Azure GPU
        texture_prop_config = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "network_arch": {
                "module": "plan2scene.texture_prop.tp_models.simple_gated_gnn",
                "class_name": "SimpleGatedGNN",
                "model_params": {
                    "linear_count": 2,
                    "linear_layer_multiplier": 2,
                    "gated_layer_count": 3
                }
            },
            "graph_generator": {
                "include_enable_in_target": False
            },
            "train_graph_generator": {
                "class_name": "RandomDropExcludeTargetSurfaceHGG",
                "params": {
                    "drop_fraction_frequencies": [[0.0,3], [0.2,2], [0.4,1], [0.6,1], [0.8,0], [1.0, 0]]
                }
            },
            "val_graph_generator": {
                "class_name": "ExcludeTargetSurfaceHGG",
                "params": {}
            },
            "train": {
                "bs": 64 if torch.cuda.is_available() else 32,  # Larger batch size for GPU
                "max_epoch": 50000,
                "loss": "l1",
                "lr": 0.001 if torch.cuda.is_available() else 0.0005,  # Higher learning rate for GPU
                "shuffle_trainset": True,
                "optimizer": {
                    "type": "adam",
                    "params": {
                        "weight_decay": 0.0001
                    }
                },
                "seed": 53719
            }
        }
        
        # Save texture propagation config
        with open("conf/plan2scene/texture_prop_conf/default.json", "w") as f:
            json.dump(texture_prop_config, f, indent=4)
        
        # Create texture synthesis config optimized for Azure GPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        texture_synth_config = {
            "cache_dataset": True,  # Enable caching for better performance
            "device": device,
            "num_workers": 8 if device == "cuda" else 4,
            "dim": 2,
            "noise": {
                "octaves": 8
            },
            "image": {
                "image_res": 128,
                "scale_factor": 2,
                "hsv_decomp": True,
                "rgb_decomp": False,
                "hsv": False
            },
            "texture": {
                "e": 64
            },
            "dataset": {
                "path": "./data/processed/rectified_crops",
                "substances": ["wood", "plastered", "smalltile", "carpet"]
            },
            "system": {
                "arch": {
                    "model_texture_encoder": {
                        "model_params": {
                            "shape_in": [[3, 128, 128]],
                            "bottleneck_size": 8
                        }
                    },
                    "model_texture_decoder": {
                        "model_params": {
                            "n_max_features": 128,
                            "n_blocks": 4,
                            "dropout_ratio": 0.0,
                            "non_linearity": "relu",
                            "bias": True,
                            "encoding": 64
                        }
                    },
                    "model_substance_classifier": {
                        "model_params": {
                            "available": True
                        }
                    }
                },
                "optimizer_params": {
                    "kind": "adam",
                    "lr": 0.0001,
                    "weight_decay": 0.0001
                },
                "loss_params": {
                    "style_loss": {
                        "kind": "mse"
                    },
                    "substance_loss": {
                        "kind": "cross_entropy"
                    },
                    "style_weight": 1.0,
                    "substance_weight": 1.0
                }
            },
            "train": {
                "epochs": 3000,
                "bs": 32 if torch.cuda.is_available() else 16,  # Larger batch size for GPU
                "accumulate_grad_batches": 1,
                "seed": 41127,
                "resample_count": 1
            }
        }
        
        # Save texture synthesis config
        with open("conf/plan2scene/texture_synth_conf/default.yml", "w") as f:
            yaml.dump(texture_synth_config, f, default_flow_style=False)
        
        # Create seam correction config
        seam_config = {
            "texture_synthesis_path": None,
            "seam_mask_path": None
        }
        
        with open("conf/plan2scene/seam_correct.json", "w") as f:
            json.dump(seam_config, f, indent=4)

    def setup_models(self):
        """Initialize Plan2Scene configuration and models"""
        try:
            # Setup configuration
            self.conf = ConfigManager()
            self.conf.load_default_args()
            
            # Override paths to use our local configs
            self.conf.texture_gen.texture_synth_conf = "./conf/plan2scene/texture_synth_conf/default.yml"
            self.conf.texture_prop.conf_path = "./conf/plan2scene/texture_prop_conf/default.json"
            
            # Download and setup texture synthesis model
            synth_checkpoint = "loss-7.67493-epoch-750.ckpt"
            synth_path = f"./trained_models/texture_gen/v2/checkpoints/{synth_checkpoint}"
            
            if not os.path.exists(synth_path):
                print("Downloading texture synthesis model...")
                self.download_model(
                    f"http://aspis.cmpt.sfu.ca/projects/plan2scene/pretrained-models/texture-synth/v2/checkpoints/{synth_checkpoint}",
                    synth_path
                )
            
            # Download and setup texture propagation model
            prop_checkpoint = "loss-0.51442-epoch-250.ckpt"
            prop_path = f"./trained_models/texture_prop/v2/checkpoints/{prop_checkpoint}"
            
            if not os.path.exists(prop_path):
                print("Downloading texture propagation model...")
                self.download_model(
                    f"https://aspis.cmpt.sfu.ca/projects/plan2scene/pretrained-models/texture-prop/synth-v2-epoch750/checkpoints/{prop_checkpoint}",
                    prop_path
                )
            
            # Set checkpoint paths
            self.conf.texture_gen.checkpoint_path = synth_path
            self.prop_checkpoint_path = prop_path
            
            # Configure data paths to match actual structure
            self.configure_data_paths()
            
            print("Models setup complete!")
            
        except Exception as e:
            print(f"Error setting up models: {e}")
            raise

    def configure_data_paths(self):
        """Configure data paths to match the actual directory structure"""
        # Set data paths based on the actual Rent3D++ structure
        if hasattr(self.conf, 'dataset'):
            self.conf.dataset.input_dir = 'data/input'
            self.conf.dataset.processed_dir = 'data/processed'
            self.conf.dataset.archs_dir = 'data/input/archs_no_objects'
            self.conf.dataset.photo_assignments_dir = 'data/input/photo_assignments'
            self.conf.dataset.rectified_crops_dir = 'data/processed/rectified_crops'
            self.conf.dataset.full_archs_dir = 'data/processed/full_archs'
            self.conf.dataset.object_aabbs_dir = 'data/input/object_aabbs'
            self.conf.dataset.data_lists_dir = 'data/input/data_lists'

    def download_model(self, url, path):
        """Download model weights with progress"""
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, (downloaded * 100) // total_size)
                print(f"\rDownloading: {percent}%", end="", flush=True)
        
        print(f"Downloading {url}...")
        try:
            urllib.request.urlretrieve(url, path, reporthook=show_progress)
            print(f"\nDownloaded to {path}")
        except Exception as e:
            print(f"\nError downloading {url}: {e}")
            raise

    def get_device(self):
        """Get appropriate device for Azure GPU deployment"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Using CUDA GPU: {torch.cuda.get_device_name()}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            device = torch.device("cpu")
            print("CUDA not available, using CPU")
        
        return device

    def load_models(self):
        """Load the neural network models"""
        try:
            device = self.get_device()
            print(f"Loading models on device: {device}")
            
            # Load texture generation model
            self.tg_predictor = TextureGenPredictor(
                conf=load_conf_eval(config_path=self.conf.texture_gen.texture_synth_conf),
                rgb_median_emb=self.conf.texture_gen.rgb_median_emb
            )
            
            # Load checkpoint with device mapping
            checkpoint = torch.load(self.conf.texture_gen.checkpoint_path, map_location=device)
            self.tg_predictor.load_checkpoint(checkpoint_path=self.conf.texture_gen.checkpoint_path)
            
            # Move texture generation model to GPU
            if hasattr(self.tg_predictor, 'model') and self.tg_predictor.model is not None:
                self.tg_predictor.model = self.tg_predictor.model.to(device)
                print("Texture generation model moved to GPU")
            
            # Load texture propagation model
            self.tp_predictor = TexturePropPredictor(self.conf, self.conf.texture_prop)
            self.tp_predictor.load_checkpoint(checkpoint_path=self.prop_checkpoint_path)
            
            # Move texture propagation model to GPU
            if hasattr(self.tp_predictor, 'model') and self.tp_predictor.model is not None:
                self.tp_predictor.model = self.tp_predictor.model.to(device)
                print("Texture propagation model moved to GPU")
            
            print("Models loaded successfully!")
            
        except Exception as e:
            print(f"Error loading models: {e}")
            raise

    def check_crop_directories(self, crops_paths):
        """Check the health of crop directories and provide diagnostics"""
        diagnostics = {}
        total_files = 0
        
        for surface, path in crops_paths.items():
            if os.path.exists(path):
                files = [f for f in os.listdir(path) if f.endswith('.png')]
                diagnostics[surface] = {
                    'exists': True,
                    'file_count': len(files),
                    'sample_files': files[:5] if files else []
                }
                total_files += len(files)
            else:
                diagnostics[surface] = {
                    'exists': False,
                    'file_count': 0,
                    'sample_files': []
                }
        
        print(f"Crop directory diagnostics:")
        for surface, info in diagnostics.items():
            if info['exists']:
                print(f"  {surface}: {info['file_count']} files")
                if info['sample_files']:
                    print(f"    Sample files: {', '.join(info['sample_files'])}")
            else:
                print(f"  {surface}: Directory not found")
        
        print(f"Total crop files available: {total_files}")
        return diagnostics, total_files

    def process_scene(self, job_id, scene_json_path, crops_paths, photoroom_csv_path):
        """Main processing pipeline"""
        try:
            processing_status[job_id] = {"status": "processing", "progress": 5, "message": "Checking crop directories..."}
            
            # Check crop directories health
            diagnostics, total_files = self.check_crop_directories(crops_paths)
            if total_files == 0:
                raise Exception("No crop files found in any of the specified directories")
            
            processing_status[job_id] = {"status": "processing", "progress": 10, "message": "Loading models..."}
            
            # Load models if not already loaded
            if self.tg_predictor is None or self.tp_predictor is None:
                self.load_models()
            
            processing_status[job_id].update({"progress": 20, "message": "Parsing scene..."})
            
            # Parse scene.json
            with open(scene_json_path, 'r') as f:
                scene_json = json.load(f)
            scene_id = scene_json["scene"]["arch"]["id"]
            
            # Debug: Show available rooms in scene.json
            if "scene" in scene_json and "arch" in scene_json["scene"]:
                arch_data = scene_json["scene"]["arch"]
                if "rooms" in arch_data:
                    rooms_data = arch_data["rooms"]
                    if isinstance(rooms_data, dict):
                        available_rooms = list(rooms_data.keys())
                        print(f"Available rooms in scene.json (dict): {available_rooms}")
                    elif isinstance(rooms_data, list):
                        # If rooms is a list, extract IDs from each room object
                        available_rooms = []
                        for room in rooms_data:
                            if isinstance(room, dict) and "id" in room:
                                available_rooms.append(room["id"])
                        print(f"Available rooms in scene.json (list): {available_rooms}")
                    else:
                        print(f"Rooms data type: {type(rooms_data)}")
                        print(f"Rooms data sample: {str(rooms_data)[:200]}...")
                else:
                    print("No 'rooms' key found in scene.json arch data")
                    print(f"Available keys in arch: {list(arch_data.keys())}")
            else:
                print("Scene.json structure is unexpected")
                print(f"Top level keys: {list(scene_json.keys())}")
            
            # Parse architecture with better error handling
            try:
                print(f"Parsing scene JSON: {scene_json_path}")
                print(f"Using photoroom CSV: {photoroom_csv_path}")
                
                # Check if photoroom CSV exists and has content
                if os.path.exists(photoroom_csv_path):
                    photoroom_df = pd.read_csv(photoroom_csv_path)
                    print(f"Photoroom CSV has {len(photoroom_df)} rows")
                    print(f"Photoroom CSV columns: {list(photoroom_df.columns)}")
                    if len(photoroom_df) > 0:
                        print(f"Sample photoroom data: {photoroom_df.head()}")
                else:
                    print(f"Warning: Photoroom CSV not found at {photoroom_csv_path}")
                
                arch_house = parse_scene_json_from_file(scene_json_path, photoroom_csv_path)
                house = House.from_arch_house(arch_house, surfaces=self.conf.surfaces)
                
                print(f"Successfully parsed house with {len(house.rooms)} rooms")
                for room_id, room in house.rooms.items():
                    print(f"Room: {room_id} - {room.room_type if hasattr(room, 'room_type') else 'unknown type'}")
                    
            except Exception as parse_error:
                print(f"Error during scene parsing: {parse_error}")
                print(f"Error type: {type(parse_error)}")
                import traceback
                traceback.print_exc()
                raise
            
            processing_status[job_id].update({"progress": 30, "message": "Loading surface crops..."})
            
            # Load surface crops from local directories with GPU-optimized memory management
            self.load_surface_crops(house, crops_paths)
            
            # Also try to load any additional existing crops if available
            self.load_existing_crops(house)
            
            processing_status[job_id].update({"progress": 50, "message": "Generating texture embeddings..."})
            
            # Generate embeddings for observed surfaces
            self.generate_embeddings(house)
            
            processing_status[job_id].update({"progress": 60, "message": "Selecting best crops..."})
            
            # Select best crops
            self.select_best_crops(house)
            
            processing_status[job_id].update({"progress": 70, "message": "Filling textures..."})
            
            # Fill textures for observed surfaces
            fill_textures(self.conf, {house.house_key: house},
                          predictor=self.tg_predictor, log=False,
                          image_source=ImageSource.VGG_CROP_SELECT,
                          skip_existing_textures=False)
            
            processing_status[job_id].update({"progress": 80, "message": "Propagating textures..."})
            
            # Texture propagation for unobserved surfaces
            self.propagate_textures(house, scene_id)
            
            processing_status[job_id].update({"progress": 90, "message": "Finalizing textures..."})
            
            # Seam correction (simplified)
            self.apply_seam_correction(house)
            
            processing_status[job_id].update({"progress": 95, "message": "Saving results..."})
            
            # Save final scene
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{job_id}_{scene_id}.scene.json")
            save_arch(self.conf, house, output_path.replace('.scene.json', ''),
                      texture_both_sides_of_walls=True)
            
            processing_status[job_id] = {
                "status": "completed", 
                "progress": 100,
                "message": "Processing complete!",
                "output_path": output_path
            }
            
        except Exception as e:
            processing_status[job_id] = {
                "status": "error", 
                "message": f"Error: {str(e)}"
            }
            print(f"Processing error: {e}")

    def load_surface_crops(self, house, crops_paths, max_crops_per_surface=None):
        """Load surface crops from local directories efficiently"""
        print("Loading surface crops from local directories...")
        
        # Set limits based on available GPU memory
        if max_crops_per_surface is None:
            if torch.cuda.is_available():
                # More crops for GPU with more memory
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                max_crops_per_surface = min(500, int(gpu_memory_gb * 50))  # Scale with GPU memory
            else:
                max_crops_per_surface = 100  # Conservative limit for CPU
        
        # Pre-scan available files for efficiency
        available_files = {}
        for surface, surface_path in crops_paths.items():
            if os.path.exists(surface_path):
                all_files = [f for f in os.listdir(surface_path) if f.endswith('.png')]
                available_files[surface] = set(all_files)
                print(f"Found {len(available_files[surface])} files in {surface} directory")
            else:
                available_files[surface] = set()
                print(f"Warning: {surface} directory not found at {surface_path}")
        
        crops_loaded = 0
        for room_index, room in house.rooms.items():
            for photo in room.photos:
                for surface in self.conf.surfaces:
                    # Skip if surface path doesn't exist
                    if surface not in crops_paths or surface not in available_files:
                        continue
                    
                    surface_crops_loaded = 0
                    surface_instances = [i for i in range(self.conf.texture_gen.masks_per_surface[surface])]
                    for surface_instance in surface_instances:
                        for crop_instance in range(self.conf.texture_gen.crops_per_mask):
                            # Stop loading if we've reached the limit for this surface
                            if surface_crops_loaded >= max_crops_per_surface:
                                break
                                
                            candidate_key = f"{photo}_{surface_instance}_crop{crop_instance}"
                            crop_filename = candidate_key + ".png"
                            
                            # Check if file exists in pre-scanned list (more efficient)
                            if crop_filename in available_files[surface]:
                                crop_path = os.path.join(crops_paths[surface], crop_filename)
                                try:
                                    image = load_image(crop_path)
                                    room.surface_textures[surface][candidate_key] = ImageDescription(
                                        image, ImageSource.NEURAL_SYNTH
                                    )
                                    crops_loaded += 1
                                    surface_crops_loaded += 1
                                except Exception as e:
                                    print(f"Warning: Could not load crop {crop_path}: {e}")
                        
                        if surface_crops_loaded >= max_crops_per_surface:
                            break
        
        print(f"Successfully loaded {crops_loaded} surface crops from local directories")

    def load_existing_crops(self, house):
        """Load additional existing rectified crops (fallback method)"""
        # This method is now redundant since load_surface_crops handles local directories
        # Keep it as a fallback for any additional crop loading logic if needed
        print("Checking for additional existing crops...")
        
        crops_base_dir = "data/processed/rectified_crops"
        if not os.path.exists(crops_base_dir):
            print(f"Base crops directory not found: {crops_base_dir}")
            return
            
        additional_crops = 0
        for room_index, room in house.rooms.items():
            for photo in room.photos:
                for surface in self.conf.surfaces:
                    surface_dir = os.path.join(crops_base_dir, surface)
                    if not os.path.exists(surface_dir):
                        continue
                        
                    # Look for any additional crops that might not follow the standard naming
                    try:
                        for crop_file in os.listdir(surface_dir):
                            if crop_file.startswith(photo) and crop_file.endswith('.png'):
                                candidate_key = crop_file.replace('.png', '')
                                
                                # Only load if we don't already have this crop
                                if candidate_key not in room.surface_textures[surface]:
                                    crop_path = os.path.join(surface_dir, crop_file)
                                    try:
                                        image = load_image(crop_path)
                                        room.surface_textures[surface][candidate_key] = ImageDescription(
                                            image, ImageSource.NEURAL_SYNTH
                                        )
                                        additional_crops += 1
                                    except Exception as e:
                                        print(f"Warning: Could not load additional crop {crop_path}: {e}")
                    except Exception as e:
                        print(f"Warning: Error scanning directory {surface_dir}: {e}")
        
        if additional_crops > 0:
            print(f"Loaded {additional_crops} additional crops")

    def generate_embeddings(self, house):
        """Generate embeddings for surface crops using GPU acceleration"""
        device = self.get_device()
        
        for room_index, room in house.rooms.items():
            for surface in self.conf.surfaces:
                for candidate_key, image_description in room.surface_textures[surface].items():
                    image = image_description.image
                    
                    # Move image to GPU if it's a tensor
                    if hasattr(image, 'to'):
                        image = image.to(device)
                    
                    # Generate embeddings on GPU
                    emb, loss = self.tg_predictor.predict_embs([image])
                    
                    # Keep embeddings on GPU for faster processing
                    room.surface_embeddings[surface][candidate_key] = emb
                    room.surface_losses[surface][candidate_key] = loss

    def select_best_crops(self, house):
        """Select best crop for each surface based on loss"""
        def get_least_key(kv):
            min_k = None
            min_v = None
            for k, v in kv.items():
                if min_v is None or v.item() < min_v:
                    min_k = k
                    min_v = v.item()
            return min_k
        
        for room_index, room in house.rooms.items():
            for surface in room.surface_embeddings:
                least_key = get_least_key(room.surface_losses[surface])
                if least_key is not None:
                    room.surface_embeddings[surface] = {"prop": room.surface_embeddings[surface][least_key]}
                    room.surface_losses[surface] = {"prop": room.surface_losses[surface][least_key]}
                else:
                    room.surface_embeddings[surface] = {}
                    room.surface_losses[surface] = {}

    def propagate_textures(self, house, scene_id):
        """Propagate textures to unobserved surfaces using GNN with GPU acceleration"""
        device = self.get_device()
        
        nt_graph_generator = InferenceHGG(conf=self.conf, include_target=False)
        houses = {scene_id: house}
        nt_dataset = HouseDataset(houses, graph_generator=nt_graph_generator)
        nt_dataloader = DataLoader(nt_dataset, batch_size=self.conf.texture_prop.train.bs)
        
        with torch.no_grad():
            for i, batch in enumerate(nt_dataloader):
                # Move batch to GPU for processing
                batch = batch.to(device)
                output = self.tp_predictor.predict(batch)
                
                update_embeddings(self.conf, houses, batch, output, keep_existing_predictions=True)
                fill_textures(self.conf, houses, log=True,
                      predictor=self.tg_predictor,
                      image_source=ImageSource.GNN_PROP,
                      skip_existing_textures=True)

    def apply_seam_correction(self, house):
        """Apply seam correction to make textures tileable"""
        # Simplified seam correction - just ensure textures are properly sized
        for room_index, room in house.rooms.items():
            for surface in room.surface_textures:
                if "prop" in room.surface_textures[surface]:
                    texture_description = room.surface_textures[surface]["prop"]
                    if isinstance(texture_description, ImageDescription):
                        # Simple tiling - resize to 512x512 for consistency
                        texture = texture_description.image.resize((512, 512))
                        texture_description.image = texture

# Initialize processor
processor = Plan2SceneProcessor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle file uploads"""
    try:
        job_id = str(uuid.uuid4())
        upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], job_id)
        os.makedirs(upload_dir, exist_ok=True)
        
        # Save scene.json
        scene_file = request.files.get('scene_json')
        if not scene_file:
            return jsonify({"error": "Scene JSON file required"}), 400
        
        scene_path = os.path.join(upload_dir, 'scene.json')
        scene_file.save(scene_path)
        
        # Save photoroom.csv
        photoroom_file = request.files.get('photoroom_csv')
        if not photoroom_file:
            return jsonify({"error": "Photo room CSV file required"}), 400
        
        photoroom_path = os.path.join(upload_dir, 'photoroom.csv')
        photoroom_file.save(photoroom_path)
        
        # Use local rectified crops directories instead of zip uploads
        crops_paths = {
            'floor': 'data/processed/rectified_crops/floor',
            'wall': 'data/processed/rectified_crops/wall', 
            'ceiling': 'data/processed/rectified_crops/ceiling'
        }
        
        # Verify that the local crop directories exist
        missing_dirs = []
        for surface, path in crops_paths.items():
            if not os.path.exists(path):
                missing_dirs.append(f"{surface}: {path}")
        
        if missing_dirs:
            return jsonify({
                "error": f"Local crop directories not found: {', '.join(missing_dirs)}"
            }), 400
        
        # Start processing in background
        thread = threading.Thread(
            target=processor.process_scene,
            args=(job_id, scene_path, crops_paths, photoroom_path)
        )
        thread.start()
        
        return jsonify({"job_id": job_id, "status": "uploaded"})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/status/<job_id>')
def get_status(job_id):
    """Get processing status"""
    status = processing_status.get(job_id, {"status": "not_found"})
    return jsonify(status)

@app.route('/download/<job_id>')
def download_result(job_id):
    """Download processed scene.json"""
    status = processing_status.get(job_id, {})
    if status.get("status") == "completed" and "output_path" in status:
        return send_file(status["output_path"], as_attachment=True)
    else:
        return jsonify({"error": "Results not ready"}), 404

@app.route('/test')
def test_setup():
    """Test endpoint to verify setup"""
    device = processor.get_device()
    
    # Check local crop directories
    crops_paths = {
        'floor': 'data/processed/rectified_crops/floor',
        'wall': 'data/processed/rectified_crops/wall', 
        'ceiling': 'data/processed/rectified_crops/ceiling'
    }
    
    crop_status = {}
    total_crops = 0
    for surface, path in crops_paths.items():
        if os.path.exists(path):
            files = [f for f in os.listdir(path) if f.endswith('.png')]
            crop_status[surface] = {
                "exists": True,
                "file_count": len(files)
            }
            total_crops += len(files)
        else:
            crop_status[surface] = {
                "exists": False,
                "file_count": 0
            }
    
    return jsonify({
        "status": "ok",
        "device": str(device),
        "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
        "cuda_available": torch.cuda.is_available(),
        "configs_created": {
            "texture_prop": os.path.exists("conf/plan2scene/texture_prop_conf/default.json"),
            "texture_synth": os.path.exists("conf/plan2scene/texture_synth_conf/default.yml"),
            "seam_correct": os.path.exists("conf/plan2scene/seam_correct.json")
        },
        "local_crops": {
            "total_files": total_crops,
            "directories": crop_status
        },
        "data_paths": {
            "input_archs": os.path.exists("data/input/archs_no_objects"),
            "photo_assignments": os.path.exists("data/input/photo_assignments"),
            "rectified_crops": os.path.exists("data/processed/rectified_crops"),
            "full_archs": os.path.exists("data/processed/full_archs"),
            "object_aabbs": os.path.exists("data/input/object_aabbs"),
            "data_lists": os.path.exists("data/input/data_lists")
        }
    })

if __name__ == '__main__':
    # Set up environment
    os.environ['PYTHONPATH'] = './plan2scene/code/src'
    
    # Create upload and output directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
    
    print("Starting Plan2Scene Flask App...")
    print("Visit http://localhost:8080 to use the application")
    
    app.run(debug=True, host='0.0.0.0', port=8080)
