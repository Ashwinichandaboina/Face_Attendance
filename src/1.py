ret, frame = cam.read()
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
encs, locs = get_face_encodings_from_image(frame)

if len(locs) == 1:
    enc = encs[0]
    cv2.imwrite(f"data/enrollments/{user_id}_{count}.jpg", frame)
    encodings.append(enc)
