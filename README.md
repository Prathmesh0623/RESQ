# 🚨 RESQ-X — Autonomous Hybrid Search & Rescue Robot

### When Ground Navigation Is Not Enough, The Robot Takes Flight. 🤖🚁

RESQ-X is an Autonomous Hybrid Search & Rescue Robot designed to assist in disaster-response operations. It combines a four-wheel ground mobility system with a four-rotor aerial system, enabling it to explore challenging environments from both the ground and the air.

Developed and simulated using **Webots R2025a** and **Python**, RESQ-X brings together robotics, Physical AI, sensor integration, computer vision, motion control, and aerial robotics in a unified platform.

---

## 📌 Project Overview

Traditional ground-based rescue robots can struggle to access collapsed buildings, uneven terrain, narrow passages, and elevated locations.

RESQ-X addresses this limitation through a hybrid robotic architecture.

The robot can navigate on the ground using its wheel system and switch to aerial mobility when ground access becomes difficult. Its sensor and perception systems are designed to support environmental observation and potential victim identification.

**Core Concept:**

- Ground Mobility → Navigate through disaster terrain.
- Aerial Mobility → Fly over inaccessible areas.
- Environmental Perception → Observe surroundings using integrated sensors.
- Victim Detection → Identify potential survivors.
- Robotic Manipulation → Interact with objects and debris.

---

## 🎯 Key Features & Capabilities

### 1. Hybrid Mobility
- Four-wheel robotic ground mobility.
- Four-rotor aerial flight architecture.
- Integrated ground and flight control systems.
- Designed for movement across challenging disaster environments.

### 2. Aerial Surveillance
- Controlled takeoff and landing.
- Flight stabilization and hovering.
- Aerial movement for environmental observation.
- Surveillance of inaccessible disaster locations.

### 3. Victim Detection
- Camera-based environmental observation.
- Thermal sensing capability.
- Computer vision-based victim detection architecture.
- Designed to identify potential survivors in disaster areas.

### 4. LiDAR-Based Environment Perception
- LiDAR-based environmental scanning.
- Obstacle-distance measurement.
- Environmental awareness for navigation.
- Support for safer movement through complex terrain.

### 5. Robotic Manipulation
- Robotic arm mechanism.
- Gripper-based object interaction.
- Designed for handling small objects and debris.

### 6. Multi-Sensor Integration
The platform incorporates sensing components designed to support robot control and environmental perception:

- RGB Cameras
- Thermal Camera
- LiDAR
- GPS
- IMU (Inertial Measurement Unit)
- Gyroscope
- Additional environmental sensors

### 7. Disaster Simulation Environment
A custom disaster-response environment containing:
- Damaged buildings.
- Collapsed structures.
- Damaged walls.
- Rocky terrain.
- Uneven and sloped surfaces.
- Obstacles and debris.

---

## 🏗️ System Architecture

RESQ-X consists of multiple integrated subsystems:

| Subsystem | Responsibility |
|---|---|
| Mechanical System | Robot chassis and structural components |
| Wheel Control | Ground movement |
| Flight Control | Takeoff, hovering, flight and landing |
| Rotor Mechanism | Folding rotor and propeller assembly |
| Sensor System | Camera, GPS, IMU and other sensors |
| Environment Perception | LiDAR and obstacle sensing |
| Victim Detection | Visual and thermal perception |
| Manipulator System | Robotic arm and gripper |
| Simulation Environment | Disaster scenario and terrain |

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Webots R2025a | Robotics simulation |
| Python | Robot control and integration |
| Physical AI | Intelligent robotic systems |
| Computer Vision | Visual perception |
| Deep Learning | AI-based detection |
| LiDAR | Environmental scanning |
| IMU & Gyroscope | Orientation and motion sensing |
| GPS | Position information |
| Robotics Control | Ground and aerial movement |

---

## ⚙️ Project Setup & Execution

### Prerequisites

- Windows operating system.
- Webots R2025a.
- Python environment configured for the Webots controller.
- RESQ-X project files.

### Project Location

```text
D:\resq_project
```

### Run the Project

**Step 1:** Open Command Prompt (CMD).

**Step 2:** Execute the following command:

```cmd
"D:\webots\msys64\mingw64\bin\webots.exe" "D:\resq_project\worlds\resq_auto.wbt"
```

**Step 3:** Wait for Webots to load the simulation environment.

**Step 4:** Press the Play button to start the simulation.

---

## 🧩 Challenges Faced & Solutions

### 1. Flight Stability
Maintaining stable takeoff, hovering, and aerial movement was challenging.

**Solution:** Worked on rotor thrust calculations, flight physics, and attitude-control logic to improve flight stability.

### 2. Sensor Integration
Integrating multiple sensors and ensuring correct communication between devices and controllers required careful debugging.

**Solution:** Verified device configurations, sensor values, and controller-device connections.

### 3. Mechanical Design & Simulation
Integrating ground mobility, folding rotor mechanisms, and aerial components into one robotic platform required multiple design iterations.

**Solution:** Used iterative simulation, debugging, and mechanical adjustments to improve component integration.

---

## 💡 What Makes RESQ-X Different?

Unlike a conventional ground-based rescue robot, RESQ-X combines two mobility approaches in one platform.

**Ground + Air + Perception + Manipulation**

This hybrid approach provides a foundation for exploring how intelligent robotic systems can support search-and-rescue operations in challenging disaster environments.

---

## 🚀 Future Scope

Potential improvements and extensions include:

- AI-powered autonomous victim detection.
- Advanced obstacle avoidance.
- SLAM-based mapping and localization.
- Autonomous path planning.
- Multi-sensor data fusion.
- Intelligent mission planning.
- Real-time video surveillance.
- Real-world hardware implementation and testing.

---

## 🎓 Learning Outcomes

Through RESQ-X, I explored and developed practical knowledge in:

- Physical AI and robotics.
- Hybrid robotic system design.
- Webots simulation and Python integration.
- Flight dynamics and motion control.
- Sensor integration and environmental perception.
- Computer vision and deep learning concepts.
- Mechanical system integration.
- Debugging complex robotic simulations.

---

## 👨‍💻 Project Information

**Project:** RESQ-X — Autonomous Hybrid Search & Rescue Robot

**Domain:** Physical AI | Robotics | Autonomous Systems | Search & Rescue

**Simulation Platform:** Webots R2025a

**Programming Language:** Python

**Project Type:** Hybrid Ground and Aerial Robotics

---

## 🤝 Connect & Collaborate

I am interested in connecting with developers, researchers, and professionals working in:

- Physical AI
- Robotics Engineering
- Autonomous Systems
- Computer Vision
- Artificial Intelligence & Machine Learning
- Aerial Robotics

**Building intelligent machines to solve real-world challenges!**

---

⭐ If you find this project interesting, consider giving the repository a star and sharing your feedback.

#RESQX #PhysicalAI #Robotics #SearchAndRescue #AutonomousRobots #Webots #Python #ArtificialIntelligence
