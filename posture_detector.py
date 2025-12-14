import cv2
import time
import math as m
import mediapipe as mp

import warnings
warnings.filterwarnings("ignore")

mp_pose = mp.solutions.pose
mp_holistic = mp.solutions.holistic

def findDistance(x1, y1, x2, y2):
    dist = m.sqrt((x2-x1)**2+(y2-y1)**2)
    return dist

# Calculate angle.
def findAngle(x1, y1, x2, y2):
    """
    Calculate angle between vector (x1,y1)->(x2,y2) and vertical (0, -1).
    
    Args:
        x1, y1: Pivot point (e.g., shoulder)
        x2, y2: End point (e.g., ear)
    
    Returns:
        Angle in degrees [0, 180]. 
        0° = perfectly vertical
        90° = horizontal
        180° = upside down
    """
    # Vector from pivot to end point
    vx = x2 - x1
    vy = y2 - y1
    
    # Vertical reference vector (0, -1) 
    # Note: image y increases downward, so -1 points upward
    ref_x = 0.0
    ref_y = -1.0
    
    # Dot product: v · ref
    dot_product = vx * ref_x + vy * ref_y
    
    # Magnitude of vector v
    magnitude = m.sqrt(vx * vx + vy * vy)
    
    # Handle edge case: if magnitude is near zero, return 0
    if magnitude < 1e-6:
        return 0.0
    
    # Cosine of angle
    cos_theta = dot_product / magnitude
    
    # Clamp to [-1, 1] to avoid numerical errors in acos
    cos_theta = max(-1.0, min(1.0, cos_theta))
    
    # Calculate angle in radians then convert to degrees
    angle_radians = m.acos(cos_theta)
    angle_degrees = m.degrees(angle_radians)
    
    return angle_degrees


def sendWarning(image, bad_time_seconds, frame_count):
    """
    Draw a blinking warning text on the frame.
    Visible only for part of the cycle to create a blink effect.
    """
    # Blink: show for 10 frames, hide for 10 frames (period = 20)
    if frame_count % 20 < 10:
        h, w = image.shape[:2]
        msg = f"BAD POSTURE: {int(bad_time_seconds)}s"
        cv2.putText(
            image,
            msg,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

# Initilize frame counters.
good_frames = 0
bad_frames = 0
frame_count = 0

# Font type.
font = cv2.FONT_HERSHEY_SIMPLEX

# Colors.
blue = (255, 127, 0)
red = (50, 50, 255)
green = (127, 255, 0)
dark_blue = (127, 20, 0)
light_green = (127, 233, 100)
yellow = (0, 255, 255)
pink = (255, 0, 255)

# Initialize mediapipe pose class.
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Initialize video capture object to use webcam.
cap = cv2.VideoCapture(0)   

# Meta.
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_size = (width, height)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Initialize video writer.
video_output = cv2.VideoWriter('output.mp4', fourcc, fps, frame_size)

print('Processing..')
while cap.isOpened():
    # Capture frames.
    success, image = cap.read()
    if not success:
        print("Null.Frames")
        break
    
    # increment frame counter each frame
    frame_count += 1
    
    # Get fps.
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Get height and width.
    h, w = image.shape[:2]

    # Convert the BGR image to RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image.
    keypoints = pose.process(image)
    if not keypoints.pose_landmarks:
        cv2.putText(image, "No pose detected", (10, 30), font, 0.9, red, 2)
        video_output.write(image)
        cv2.imshow("Posture corrector", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    # Convert the image back to BGR.
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Use lm and lmPose as representative of the following methods.
    lm = keypoints.pose_landmarks
    lmPose = mp_pose.PoseLandmark

    # Check landmark visibility before using them
    MIN_VISIBILITY = 0.6
    l_shldr_vis = lm.landmark[lmPose.LEFT_SHOULDER].visibility
    r_shldr_vis = lm.landmark[lmPose.RIGHT_SHOULDER].visibility
    l_ear_vis = lm.landmark[lmPose.LEFT_EAR].visibility
    l_hip_vis = lm.landmark[lmPose.LEFT_HIP].visibility

    if (l_shldr_vis < MIN_VISIBILITY or r_shldr_vis < MIN_VISIBILITY or 
        l_ear_vis < MIN_VISIBILITY or l_hip_vis < MIN_VISIBILITY):
        cv2.putText(image, "Low visibility - adjusting camera", (10, 30), font, 0.9, yellow, 2)
        video_output.write(image)
        cv2.imshow("Posture corrector", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue


    # Acquire the landmark coordinates.
    # Left shoulder.
    l_shldr_x = int(lm.landmark[lmPose.LEFT_SHOULDER].x * w)
    l_shldr_y = int(lm.landmark[lmPose.LEFT_SHOULDER].y * h)
    # Right shoulder
    r_shldr_x = int(lm.landmark[lmPose.RIGHT_SHOULDER].x * w)
    r_shldr_y = int(lm.landmark[lmPose.RIGHT_SHOULDER].y * h)
    # Left ear.
    l_ear_x = int(lm.landmark[lmPose.LEFT_EAR].x * w)
    l_ear_y = int(lm.landmark[lmPose.LEFT_EAR].y * h)
    # Left hip.
    l_hip_x = int(lm.landmark[lmPose.LEFT_HIP].x * w)
    l_hip_y = int(lm.landmark[lmPose.LEFT_HIP].y * h)

    # Calculate distance between left shoulder and right shoulder points.
    offset = findDistance(l_shldr_x, l_shldr_y, r_shldr_x, r_shldr_y)

    # Assist to align the camera to point at the side view of the person.
    # Offset threshold is 30
    if offset < 100:
        cv2.putText(image, str(int(offset)) + ' Aligned', (w - 150, 30), font, 0.9, green, 2)
    else:
        cv2.putText(image, str(int(offset)) + ' Not Aligned', (w - 150, 30), font, 0.9, red, 2)

    # Calculate angles.
    neck_inclination = findAngle(l_shldr_x, l_shldr_y, l_ear_x, l_ear_y)
    torso_inclination = findAngle(l_hip_x, l_hip_y, l_shldr_x, l_shldr_y)

    # Draw landmarks.
    cv2.circle(image, (l_shldr_x, l_shldr_y), 7, yellow, -1)
    cv2.circle(image, (l_ear_x, l_ear_y), 7, yellow, -1)

    # Let's take y - coordinate of P3 100px above x1,  for display elegance.
    # Although we are taking y = 0 while calculating angle between P1,P2,P3.
    cv2.circle(image, (l_shldr_x, l_shldr_y - 100), 7, yellow, -1)
    cv2.circle(image, (r_shldr_x, r_shldr_y), 7, pink, -1)
    cv2.circle(image, (l_hip_x, l_hip_y), 7, yellow, -1)

    # Similarly, here we are taking y - coordinate 100px above x1. 
    cv2.circle(image, (l_hip_x, l_hip_y - 100), 7, yellow, -1)

    # Text string for display.
    angle_text_string = 'Neck : ' + str(int(neck_inclination)) + '  Torso : ' + str(int(torso_inclination))

    # Determine whether good posture or bad posture.
    # The threshold angles have been set based on intuition.
    if neck_inclination < 40 and torso_inclination < 10:
        bad_frames = 0
        good_frames += 1

        cv2.putText(image, angle_text_string, (10, 30), font, 0.9, light_green, 2)
        cv2.putText(image, str(int(neck_inclination)), (l_shldr_x + 10, l_shldr_y), font, 0.9, light_green, 2)
        cv2.putText(image, str(int(torso_inclination)), (l_hip_x + 10, l_hip_y), font, 0.9, light_green, 2)

        # Join landmarks.
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), green, 4)
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), green, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), green, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), green, 4)

    else:
        good_frames = 0
        bad_frames += 1

        cv2.putText(image, angle_text_string, (10, 30), font, 0.9, red, 2)
        cv2.putText(image, str(int(neck_inclination)), (l_shldr_x + 10, l_shldr_y), font, 0.9, red, 2)
        cv2.putText(image, str(int(torso_inclination)), (l_hip_x + 10, l_hip_y), font, 0.9, red, 2)

        # Join landmarks.
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), red, 4)
        cv2.line(image, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), red, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), red, 4)
        cv2.line(image, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), red, 4)

    # Calculate the time of remaining in a particular posture.
    good_time = (1 / fps) * good_frames
    bad_time =  (1 / fps) * bad_frames

    # Pose time.
    if good_time > 0:
        time_string_good = 'Good Posture Time : ' + str(round(good_time, 1)) + 's'
        cv2.putText(image, time_string_good, (10, h - 20), font, 0.9, green, 2)
    else:
        time_string_bad = 'Bad Posture Time : ' + str(round(bad_time, 1)) + 's'
        cv2.putText(image, time_string_bad, (10, h - 20), font, 0.9, red, 2)

    # If you stay in bad posture for more than 2 minutes (120s) send an alert.
    if bad_time > 120:
        sendWarning(image, bad_time, frame_count)
    # Write frames.
    video_output.write(image)

    cv2.imshow("Posture corrector", image)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


print('Finished.')

cap.release()
video_output.release()
cv2.destroyAllWindows()