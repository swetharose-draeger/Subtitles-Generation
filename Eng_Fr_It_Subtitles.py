from pathlib import Path

# Input files
vtt_file = Path("C:\\Users\\maliyaka\\Downloads\\subtitles_german_kopplungsvideo_29.09.vtt")   # German subtitles with timestamps
txt_file = Path("C:\\Users\\maliyaka\\Downloads\\italian_kopplungsvideo_29.09.txt")   # English subtitles, line by line
output_file = Path("C:\\Users\\maliyaka\\Downloads\\subtitles_italian_kopplungsvideo_29.09.vtt")

# Read the English lines
with open(txt_file, "r", encoding="utf-8") as f:
    english_lines = [line.strip() for line in f if line.strip()]                

# Read the German VTT
with open(vtt_file, "r", encoding="utf-8") as f:
    vtt_lines = f.readlines()

new_vtt = []
line_idx = 0

for line in vtt_lines:
    # Detect lines that are not timestamps or metadata
    if line.strip() and not ("-->" in line or line.startswith("WEBVTT") or line.strip().isdigit()):
        # Replace with English line if available
        if line_idx < len(english_lines):
            new_vtt.append(english_lines[line_idx] + "\n")
            line_idx += 1
        else:
            new_vtt.append(line)  # fallback
    else:
        new_vtt.append(line)

# Write out the new English VTT
with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(new_vtt)

print(f"✅ New subtitles written to {output_file}")
