#!/bin/bash

# === CONFIGURATION ===
BAG_PATH="$1"  # Le chemin vers ton rosbag en argument
READ_AHEAD_QUEUE_SIZE=1000  # Option recommandée pour éviter les warnings

# === CHECK ARGUMENT ===
if [ -z "$BAG_PATH" ]; then
  echo "Usage: $0 <path_to_rosbag>"
  exit 1
fi

# === LANCER ROSBAG PLAY ===
echo "Playing ROS2 bag: $BAG_PATH"
ros2 bag play "$BAG_PATH" --read-ahead-queue-size $READ_AHEAD_QUEUE_SIZE --storage mcap