workspace {
    name "LABS"
    description "Teleoperation-based robot learning system based on Franka robots"

    model {
        user = person "Operator" "Human operator controlling the robot system and data recording workflow"

        group "Station Hardware" {
            # External teleoperation devices
            teleopSystem = softwareSystem "Teleoperation Devices" "External control devices and their ROS interfaces" {
                tags "TeleopDevice"

                # GELLO wearable
                gelloHardware = container "GELLO Hardware" "Physical wearable device" "Haptic Device" {
                    tags "InputDevice"
                }
                gelloSoftware = container "GELLO Software" "gello_software ROS driver" "ROS 2/Python" {
                    tags "ROSDriver"
                }

                # Franka leader robots used for teleoperation
                fr3Leader = container "FR3 Leader Robot" "Single arm Franka FR3 used as leader" "Physical Robot" {
                    tags "PhysicalRobot"
                }
                fr3DuoLeader = container "FR3 Leader Duo" "Dual arm Franka FR3 leader" "Physical Robot" {
                    tags "PhysicalRobot"
                }
                fr3Teleop = container "fr3_ros2_teleop" "Leader control stack" "ROS 2" {
                    tags "ROSInterface"
                }

                # Additional custom devices
                teleopDevices = container "Custom Hardware" "Various teleoperation devices" "Hardware" {
                    tags "InputDevice"
                }
                teleopDrivers = container "Specific Drivers" "Device-specific ROS drivers" "ROS 2/Python" {
                    tags "ROSDriver"
                }
            }

            cameraSystem = softwareSystem "Camera System" "Head, wrist, and environmental cameras with their ROS drivers" {
                tags "SensorSystem"
                headCamera = container "Head Camera" "Primary vision sensor" "Camera Hardware" {
                    tags "CameraHardware"
                }
                wristCameras = container "Wrist Cameras" "Cameras mounted on wrists" "Camera Hardware" {
                    tags "CameraHardware"
                }
                bodyCamera = container "Body Camera" "Optional body camera for close-up views" "Camera Hardware" {
                    tags "CameraHardware"
                }
                cameraDrivers = container "Camera Drivers" "ROS drivers for camera feeds" "ROS 2/Python" {
                    tags "ROSDriver"
                }
            }

            frankaRobots = softwareSystem "Franka Robot" "Franka FR3, FR3 Duo or Mobile FR3 Duo robot system with its ROS 2 interface" {
                tags "RobotSystem"
                fr3Robot = container "FR3 Robot" "Single arm Franka FR3 robot" "Physical Robot" {
                    tags "PhysicalRobot"
                }
                fr3DuoRobot = container "FR3 Duo" "Dual arm Franka FR3 robot system" "Physical Robot" {
                    tags "PhysicalRobot"
                }
            }
        }

        dataCollectionPlatform = softwareSystem "Data Collection" "Records teleoperated demonstrations, processes the episodes and builds datasets from them" {
            tags "FrankaSWSystem"

            dataCollectionUI = container "Data Collection UI" "Dashboard for device health check monitoring, teleoperation, live camera streaming and session management" "React/Vite" {
                tags "WebApp"
            }

            dataCollectionService = container "Data Collection Service" "FastAPI services that coordinates teleop workflow, device health, and recorder commands." "FastAPI/Python" {
                tags "Service"

                episodeHandlers = component "Episode & Teleop APIs" "FastAPI endpoints for tasks, devices, teleop" "FastAPI" {
                    tags "Service"
                }
                deviceMonitor = component "Device Monitor" "Background ROS device/topic health monitor thread" "Python" {
                    tags "Service"
                }
            }

            // NOTE: workflowSM and recordingSM are logical components of dataCollectionService,
            // but are modelled as containers so that dedicated component views can be rendered for their state diagrams.
            // They are excluded from DataCollection-Containers to avoid cluttering that view.
            workflowSM = container "Workflow State Machine" "Manages robot lifecycle transitions: idle → ready → syncing → following with autorecovery on controller loss (workflow.py)" "Python" {
                tags "StateMachine"

                wfIdle = component "IDLE" "System inactive, no robot controller running" "Python" {
                    tags "StateIdle"
                }
                wfReady = component "READY" "Robot active but not accepting command input" "Python" {
                    tags "StateReady"
                }
                wfSyncing = component "SYNCING" "Robot aligning with teleop device pose" "Python" {
                    tags "StateSyncing"
                }
                wfFollowing = component "FOLLOWING" "Robot following teleop device" "Python" {
                    tags "StateFollowing"
                }
                wfAutorecovery = component "AUTORECOVERY" "A controller died; attempting to restore the ready controller" "Python" {
                    tags "StateAutorecovery"
                }
                wfIdle -> wfReady "get_ready"
                wfReady -> wfSyncing "start_syncing"
                wfSyncing -> wfFollowing "start_following"
                wfFollowing -> wfReady "get_ready"
                wfSyncing -> wfReady "get_ready"
                wfReady -> wfIdle "get_idle"
                wfSyncing -> wfIdle "get_idle"
                wfFollowing -> wfIdle "get_idle"
                wfFollowing -> wfAutorecovery "start_autorecovery"
                wfSyncing -> wfAutorecovery "start_autorecovery"
                wfReady -> wfAutorecovery "start_autorecovery"
                wfAutorecovery -> wfReady "get_ready (recovery ok)"
                wfAutorecovery -> wfIdle "get_idle (recovery failed)"
            }

            recordingSM = container "Recording State Machine" "Manages per-episode recording lifecycle: idle → recording → reviewing (recording.py)" "Python" {
                tags "StateMachine"

                recIdle = component "IDLE" "Waiting for the operator to start a new episode recording" "Python" {
                    tags "StateIdle"
                }
                recRecording = component "RECORDING" "Capturing ROS topics in MCAP for the current episode" "Python" {
                    tags "StateRecording"
                }
                recReviewing = component "REVIEWING" "Episode recorded and waiting for label (success, failure, or deletion)" "Python" {
                    tags "StateReviewing"
                }

                recIdle -> recRecording "start_recording"
                recRecording -> recReviewing "stop_recording"
                recReviewing -> recIdle "save (REVIEW_SUCCESS)"
                recReviewing -> recIdle "save (REVIEW_FAILED)"
                recReviewing -> recIdle "discard"
            }

            dataRecorderService = container "Data Recorder Service" "ROS 2 microservice for capturing and recording data streams to MCAP format" "ROS 2/FastAPI" {
                tags "Service"
            }

            dataProcessorService = container "Data Processor Service" "Batch processing daemon for storage-efficient format conversion" "Python" {
                tags "Service"
            }

            datasetBuilder = container "Dataset Builder" "Export tooling to specific format (e.g., LeRobot)" "Python CLI" {
                tags "Tooling"
            }

            stationConfig = container "Station Config & Metadata" "Configuration files for the robot, cameras, teleoperation devices and collected task" "YAML/JSON" {
                tags "Config"
            }

            rawStorage = container "Raw Episode Storage" "Raw data based on ROS 2 bags" "File System" {
                tags "FileStorage"
            }

            processedStorage = container "Processed Episode Storage" "Processed data based on AV1 videos in MCAP format" "File System" {
                tags "FileStorage"
            }
        }

        training = softwareSystem "Training" "Fine-tunes policies on LABS datasets, on the station's GPUs or on AWS Batch, and publishes checkpoints inference can load" {
            tags "FrankaSWSystem"

            trainingService = container "Training Service" "Control plane: validates jobs before any GPU time, runs them on a backend, tracks and publishes them" "FastAPI/Python" {
                tags "Service"

                jobApi = component "Job API" "Submit, list, follow, cancel and copy jobs; catalogs of recipes, presets, datasets and models" "FastAPI" {
                    tags "Service"
                }
                orchestrator = component "Job Orchestrator" "Resolves a request into an immutable JobSpec and runs the preflight checks" "Python" {
                    tags "Service"
                }
                recipeRegistry = component "Recipe Registry" "GR00T N1.7 and pi0.5 recipes: hyperparameter bounds, trainer argv, supported backends" "Python" {
                    tags "ConfigComponent"
                }
                localBackend = component "Local Docker Backend" "Starts trainer containers on the station's Docker daemon" "Python" {
                    tags "Service"
                }
                batchBackend = component "AWS Batch Backend" "Registers job definitions and submits, polls and cancels Batch jobs" "Python/boto3" {
                    tags "Service"
                }
                reconciler = component "Reconciler" "Polls each running job's backend and writes state, progress and publication back" "Python" {
                    tags "Service"
                }
                jobStore = component "Job Store" "One JSON record per job, written atomically" "File System" {
                    tags "FileStorage"
                }
                artifactStore = component "Artifact Store" "Resolves local:, s3: and hub: refs and publishes outputs with a manifest" "Python" {
                    tags "DataHandler"
                }
            }

            trainerContainer = container "Trainer" "Verifies the dataset against its manifest, runs lerobot-train unmodified, and commits checkpoints" "LeRobot/PyTorch" {
                tags "VLA"
            }

            labsTrain = container "labs-train CLI" "Command-line client of the training API" "Python CLI" {
                tags "Tooling"
            }
        }

        inference = softwareSystem "Inference" "Runs robotic foundation-model policies on the FR3 station through a per-policy contract" {
            tags "FrankaSWSystem"

            policyRuntime = container "LeRobot Sidecar" "Holds the GR00T N1.7 and pi0.5 weights on the GPU and serves predictions" "gRPC/LeRobot/PyTorch" {
                tags "VLA"
            }

            inferenceEngine = container "Inference Engine" "Orchestrates observation -> policy prediction -> command at the contract's control rate; holds no weights" "ROS 2/FastAPI" {
                tags "Service"

                inferenceOrchestrator = component "Inference Orchestrator" "Engine state machine, input readiness, coordinator handshake, reset-to-home and the control loop" "Python" {
                    tags "Service"
                }
                policyLoader = component "Checkpoint Stager" "Stages local:, hub: and s3: refs into the shared checkpoints root and checks their manifest" "Python" {
                    tags "ModelLoader"
                }
                observationAdapter = component "Observation-Action Adapter" "Maps observation topics to the model input" "ROS 2/Python" {
                    tags "DataHandler"
                }
                policyClient = component "Policy Client" "Builds the policy from a staged checkpoint ref and forwards calls to the sidecar over gRPC" "Python" {
                    tags "ThinClient"
                }
                actionBuffer = component "Blended Action Buffer" "Blends overlapping chunks and decouples policy predict rate from control rate" "Python" {
                    tags "ActionQueue"
                }
                actionRemapping = component "Action Remapping" "Maps model output to the contract's follower topics and publishes them" "ROS 2 / Python" {
                    tags "DataHandler"
                }

                inferenceOrchestrator -> observationAdapter "Drives step loop"
                inferenceOrchestrator -> policyLoader "Provides checkpoint information"
                policyLoader -> policyClient "Provides checkpoint reference"
                observationAdapter -> policyClient "Provides model-ready observation"
                policyClient -> policyRuntime "Load, reset and predict over gRPC"
                policyClient -> actionBuffer "Fills action chunks"
                actionBuffer -> actionRemapping "Emits action at control rate"
            }
        }

        group "Storage" {
            awsCloud = softwareSystem "AWS" "Optional cloud backend for training and checkpoint storage" {
                tags "StorageSystem"

                awsBatch = container "AWS Batch" "GPU compute environment and job queue" "AWS Batch/EC2" {
                    tags "Service"
                }
                s3 = container "S3" "Staged datasets and base models, private run checkpoints, published outputs" "S3" {
                    tags "FileStorage"
                }
            }

            storageSystem = softwareSystem "Data Storage" "Dataset and model storage" {
                tags "StorageSystem"
                datasets = container "Datasets" "LeRobot v3.0 datasets with a manifest" "File System" {
                    tags "FileStorage"
                }
                checkpoints = container "Model Checkpoints" "Base models, run checkpoints and published outputs, shared by training and inference" "File System" {
                    tags "FileStorage"
                }
                huggingface = container "Hugging Face Hub" "Model and dataset repository" "Cloud" {
                    tags "HuggingFace"
                }
            }
        }

        # User interactions
        user -> dataCollectionUI "Plans, labels, and monitors episodes"
        user -> gelloHardware "Controls robot joint-based movements"
        user -> teleopDevices "Controls robot via custom interface"
        user -> fr3DuoLeader "Controls leader robot"
        user -> stationConfig "Sets station-specific configuration"

        dataCollectionUI -> dataCollectionService "Start/stop teleop and recording, assign tasks and episode management"
        dataCollectionUI -> jobApi "Submits and follows training jobs from the UI"
        dataCollectionUI -> inferenceOrchestrator "Loads, starts, pauses and resets policies"
        user -> labsTrain "Submits and follows training jobs"
        labsTrain -> jobApi "Calls the training API"
        dataCollectionService -> dataCollectionUI "Streams live device health and episode event updates"

        # Core service interactions
        dataCollectionService -> stationConfig "Loads station configuration"
        dataCollectionService -> workflowSM "Drives workflow transitions"
        dataCollectionService -> recordingSM "Drives recording transitions"
        workflowSM -> recordingSM "Auto-stops active recording when leaving FOLLOWING (RecordingAutoStopListener)"
        dataCollectionService -> dataRecorderService "Start/stop recording via REST"
        dataProcessorService -> dataCollectionService "Polls episode processed status"
        // datasetBuilder -> dataCollectionService "Fetches manifests & tags"

        # Teleoperation & sensing data flow
        // gelloSoftware -> dataRecorderService "Publishes joint states (ROS 2 topics)"
        // fr3Teleop -> dataRecorderService "Publishes leader robot states"
        // teleopDrivers -> dataRecorderService "Publishes device-specific commands"
        teleopSystem -> dataRecorderService "Publishes device states and commands"
        fr3Robot -> dataRecorderService "Publishes robot state (ROS 2 topics)"

        # Camera data flow
        // headCamera -> dataRecorderService "Publishes camera feeds"
        // wristCameras -> dataRecorderService "Publishes camera feeds"
        // bodyCamera -> dataRecorderService "Publishes camera feeds"
        cameraDrivers -> dataRecorderService "Publishes camera feeds"

        # Episode storage & processing
        dataRecorderService -> rawStorage "Writes raw ROS 2 bag data"
        dataProcessorService -> rawStorage "Reads raw ROS 2 bag data"
        dataProcessorService -> processedStorage "Writes processed MCAP data"
        datasetBuilder -> processedStorage "Reads processed episodes"
        datasetBuilder -> datasets "Writes LeRobot v3.0 datasets with a manifest"
        datasetBuilder -> huggingface "Publishes public dataset releases"

        # Training flow
        jobApi -> orchestrator "Submits, dry-runs and cancels jobs"
        orchestrator -> recipeRegistry "Resolves hyperparameters and argv"
        orchestrator -> artifactStore "Verifies dataset and base-model refs"
        orchestrator -> jobStore "Creates the job record"
        orchestrator -> localBackend "Starts local jobs"
        orchestrator -> batchBackend "Starts AWS Batch jobs"
        reconciler -> localBackend "Polls state and progress"
        reconciler -> batchBackend "Polls state and logs"
        reconciler -> jobStore "Writes state and progress"
        reconciler -> artifactStore "Publishes finished outputs"
        jobApi -> inferenceOrchestrator "Asks which published outputs are staged or loaded"
        localBackend -> trainerContainer "Runs on the station GPUs (Docker)"
        batchBackend -> awsBatch "Registers definitions, submits jobs"
        awsBatch -> trainerContainer "Runs on GPU instances"
        trainerContainer -> datasets "Reads the dataset (local)"
        trainerContainer -> checkpoints "Commits run checkpoints (local)"
        trainerContainer -> s3 "Stages inputs and commits run checkpoints (AWS)"
        artifactStore -> datasets "Reads dataset manifests"
        artifactStore -> checkpoints "Publishes local outputs"
        artifactStore -> s3 "Reads dataset manifests, publishes S3 outputs"
        artifactStore -> huggingface "Fetches base models"

        # Inference flow
        policyLoader -> checkpoints "Stages and lists checkpoints"
        policyLoader -> huggingface "Downloads hub: checkpoints"
        policyLoader -> s3 "Downloads s3: checkpoints"
        policyRuntime -> checkpoints "Reads staged checkpoints (read-only)"
        cameraDrivers -> observationAdapter "Provides visual input"
        fr3DuoRobot -> observationAdapter "Reports current state"
        actionRemapping -> fr3DuoRobot "Publishes follower targets"
        inferenceOrchestrator -> fr3DuoRobot "Drives the controller-coordinator handshake"
    }

    views {
        systemLandscape "SystemLandscape" {
            include *
            // manual layout in workspace.json reads storage, pipeline and station hardware as three rows
        }

        systemContext dataCollectionPlatform "DataCollection-Context" {
            include user
            include storageSystem
            include teleopSystem
            include cameraSystem
            // excluded frankaRobots since it is parted of the inference context, but could be included if desired
            autoLayout tb
        }

        systemContext inference "Inference-Context" {
            include *
            autoLayout lr
        }

        container dataCollectionPlatform "DataCollection-Containers" {
            include *
            exclude workflowSM
            exclude recordingSM
            // one view per pipeline; the landscape shows how they connect
            exclude training inference
            // autoLayout lr
        }

        container inference "Inference-Containers" {
            include *
            autoLayout lr
        }

        container training "Training-Containers" {
            include *
            autoLayout lr
        }

        component trainingService "Training-Components" {
            include * user
            exclude inference dataCollectionPlatform
            // manual layout in workspace.json keeps AWS outside the Training boundary
        }

        component dataCollectionService "DataCollectionService-Components" {
            include *
            autoLayout lr
        }

        component workflowSM "WorkflowStateMachine" "Workflow state machine" {
            include *
            // autoLayout lr
        }

        component recordingSM "RecordingStateMachine" "Recording state machine" {
            include *
            autoLayout lr
        }

        component inferenceEngine "Inference-Components" {
            include *
            exclude training dataCollectionPlatform
            // manual layout in workspace.json keeps the control loop on one row
        }

        dynamic dataCollectionPlatform "DataRecording-Flow" "Data recording workflow" {
            user -> dataCollectionUI "Plans session and requests recording"
            dataCollectionUI -> dataCollectionService "Sends start recording command"
            dataCollectionService -> dataRecorderService "Issues start to ROS bag service"
            dataRecorderService -> rawStorage "Writes ROS 2 bag data + metadata"
            dataProcessorService -> rawStorage "Pulls raw ROS 2 bag data"
            dataProcessorService -> processedStorage "Stores processed ROS 2 bag data"
            datasetBuilder -> processedStorage "Reads processed episode bundle"
            datasetBuilder -> datasets "Uploads curated dataset"
            autoLayout lr
        }

        dynamic training "Training-Flow" "Model training workflow" {
            dataCollectionUI -> trainingService "Submits a job"
            trainingService -> datasets "Verifies the dataset manifest"
            trainingService -> trainerContainer "Starts the trainer"
            trainerContainer -> datasets "Reads the dataset"
            trainerContainer -> checkpoints "Commits checkpoints"
            trainingService -> checkpoints "Publishes the output with a manifest"
            autoLayout lr
        }

        dynamic inference "Inference-Flow" "Autonomous execution workflow" {
            inferenceEngine -> checkpoints "Stages the published checkpoint"
            inferenceEngine -> policyRuntime "Loads the policy"
            cameraDrivers -> inferenceEngine "Provides visual input"
            fr3DuoRobot -> inferenceEngine "Reports current state"
            inferenceEngine -> policyRuntime "Predicts an action chunk"
            inferenceEngine -> fr3DuoRobot "Executes action"
            autoLayout lr
        }

        styles {
            element "Person" {
                color #ffffff
                background #08427b
                shape Person
            }
            element "Software System" {
                background #1168bd
                color #ffffff
            }
            element "Container" {
                background #438dd5
                color #ffffff
            }
            element "Component" {
                background #85bbf0
                color #000000
            }
            element "WebApp" {
                background #2d88ef
                color #ffffff
            }
            element "Service" {
                background #1b2f36
                color #ffffff
            }
            element "Tooling" {
                background #607d8b
                color #ffffff
            }
            element "Config" {
                background #abdda4
                color #000000
            }
            
            # Hardware elements
            element "PhysicalRobot" {
                background #dee3e3
                color #1b2f36
                shape Robot
            }
            element "HapticDevice" {
                background #dee3e3
                color #1f77b4
                shape Component
            }
            element "CameraHardware" {
                background #dee3e3
                color #29b6f6
            }
            element "InputDevice" {
                background #dee3e3
                color #1f77b4
            }
            element "CustomDevice" {
                background #dee3e3
                color #1f77b4
            }
            
            # Software elements
            element "ROSPackage" {
                background #23294e
                color #ffffff
            }
            element "ROSNode" {
                background #23294e
                color #ffffff
            }
            element "ROSDriver" {
                background #23294e
                color #ffffff
            }
            element "ROSInterface" {
                background #23294e
                color #ffffff
            }
            element "ConfigLibrary" {
                background #5260B6
                color #ffffff
            }
            // element "ControlInterface" {
            //     background #26c6da
            //     color #ffffff
            // }
            // element "InferenceNode" {
            //     background #5aae61
            //     color #ffffff
            // }
            
            # AI/ML elements
            element "AIModel" {
                background #ff7043
                color #ffffff
                shape Component
            }
            element "VLA" {
                background #ff7043
                color #ffffff
            }
            element "TrainingFramework" {
                background #ff7043
                color #ffffff
            }
            element "TrainingScript" {
                background #ff7043
                color #ffffff
            }
            element "ModelLoader" {
                background #ff7043
                color #ffffff
            }
            element "ThinClient" {
                background #78909c
                color #ffffff
            }
            element "ActionQueue" {
                background #ff7043
                color #ffffff
            }
            
            # Configuration elements
            element "ConfigComponent" {
                background #abdda4
                color #000000
            }
            element "DataHandler" {
                background #abdda4
                color #000000
            }
            element "InterfaceLibrary" {
                background #abdda4
                color #000000
            }
            
            # Storage elements
            element "FileStorage" {
                background #cccccc
                color #000000
                shape Cylinder
            }
            element "HuggingFace" {
                background #fdbd19
                color #ffffff
                shape Cylinder
            }
            
            # System categories
            element "TeleopDevice" {
                background #1f77b4
                color #ffffff
            }
            element "RobotSystem" {
                background #dee3e3
                color #1b2f36
            }
            element "FrankaSWSystem" {
                background #1b2f36
                color #ffffff
            }
            element "AISystem" {
                background #ff7043
                color #ffffff
            }
            element "StorageSystem" {
                background #455A64
                color #ffffff
                shape Cylinder
            }
            element "SensorSystem" {
                background #29b6f6
                color #ffffff
            }

            # State machine containers
            element "StateMachine" {
                background #37474f
                color #ffffff
            }

            # State machine states
            element "StateIdle" {
                background #eceff1
                color #455a64
                shape RoundedBox
            }
            element "StateReady" {
                background #1565c0
                color #ffffff
                shape RoundedBox
            }
            element "StateSyncing" {
                background #f57c00
                color #ffffff
                shape RoundedBox
            }
            element "StateFollowing" {
                background #2e7d32
                color #ffffff
                shape RoundedBox
            }
            element "StateAutorecovery" {
                background #c62828
                color #ffffff
                shape RoundedBox
            }
            element "StateRecording" {
                background #ad1457
                color #ffffff
                shape RoundedBox
            }
            element "StateReviewing" {
                background #6a1b9a
                color #ffffff
                shape RoundedBox
            }
        }
    }
}
