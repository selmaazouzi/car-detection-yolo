mkdir corrupted_images
while read img; do
  scp scp tarik@100.104.190.61:/home/tarik/Documents/CAMERARecording/RTMapsProjectFiles/v2/Diagrams/images_kinetiz_high/"$img" corrupted_images/
done < overlays_kinetiz/images_corrupted.txt
