# Ground Truth Schemas

## data/gt_association.json
List of objects, one per person instance:
- `video` (string): Video filename
- `frame` (int): Frame index
- `track_id` (int): Track ID assigned to the person
- `bbox` (list): [x1, y1, x2, y2]
- `helmet` (bool | null): True if wearing helmet, False if not, null if uncertain/occluded
- `vest` (bool | null): True if wearing vest, False if not, null if uncertain/occluded
- `goggles` (bool | null): True if wearing goggles, False if not, null if uncertain/occluded

## data/gt_violations.json
List of objects, one per violation event:
- `video` (string): Video filename
- `track_id` (int): Track ID of the violator
- `item` (string): PPE item missing (e.g., "helmet", "vest", "goggles")
- `start_s` (float): Start time of the violation in seconds
- `end_s` (float): End time of the violation in seconds
