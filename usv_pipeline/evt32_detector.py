#!/usr/bin/env python3
"""
Find the 5-beep alignment signal among the EVT32 markers of a behavioral event CSV export,
and save the five beep rows to an Excel file in the current directory.
"""

import os
import sys

import numpy as np
import pandas as pd

from usv_pipeline.sync import BEEP_COUNT, BEEP_SPACING_S, SPACING_TOLERANCE_S, find_beep_train

EVENT_COL = 0  # event type (EVT32, Frame Marker, ...)
TIME_COL = 4   # timestamp in seconds


def load_evt32_events(csv_file_path):
    """Return the EVT32 rows of an event export as a DataFrame sorted by time.

    The export has no header; column 0 is the event type and column 4 the timestamp in seconds.
    Event names are compared after stripping whitespace, and timestamps are parsed as numbers:
    a single non-numeric cell (a header line, a blank) would otherwise make pandas read the whole
    column as text, and sorting text puts "10.5" before "9.2".
    """
    df = pd.read_csv(csv_file_path, header=None, skipinitialspace=True)
    events = df[df[EVENT_COL].astype(str).str.strip() == 'EVT32'].copy()
    events[TIME_COL] = pd.to_numeric(events[TIME_COL], errors='coerce')
    events = events.dropna(subset=[TIME_COL])
    return events.sort_values(by=TIME_COL, kind='stable').reset_index(drop=True)


def find_alignment_beeps_in_csv(csv_file_path, output_dir=None):
    """
    Find the 5 alignment beeps among the EVT32 events in a CSV export and save them to Excel.

    Args:
        csv_file_path: Path to input CSV file
        output_dir: Directory to save output (default: current directory)

    Returns:
        DataFrame with the 5 alignment beeps, or None if they can't be found
    """
    print(f"Loading CSV file: {csv_file_path}")
    evt32_df = load_evt32_events(csv_file_path)
    print(f"Found {len(evt32_df)} EVT32 events")
    if len(evt32_df) == 0:
        print("ERROR: No EVT32 events found in CSV")
        return None

    print(f"Searching for {BEEP_COUNT} beeps spaced ~{BEEP_SPACING_S * 1000:.0f}ms apart "
          f"(tolerance ±{SPACING_TOLERANCE_S * 1000:.1f}ms)...")
    timestamps = evt32_df[TIME_COL].to_numpy(dtype=float)
    beep_times = find_beep_train(timestamps)
    if beep_times is None:
        print(f"ERROR: Could not find {BEEP_COUNT} EVT32 events with ~254ms spacing")
        return None

    # Map each beep time back to its row (first match, so duplicate timestamps can't repeat a row).
    rows = [int(np.flatnonzero(timestamps == t)[0]) for t in beep_times]
    beep_df = evt32_df.iloc[rows].copy()
    spacings = np.diff(beep_times)
    beep_df['Beep_Number'] = range(1, BEEP_COUNT + 1)
    beep_df['Beep_Label'] = [f'Beep_{i}' for i in range(1, BEEP_COUNT + 1)]
    beep_df['Spacing_from_Previous'] = [None] + [f"{s * 1000:.3f} ms" for s in spacings]
    beep_df = beep_df.rename(columns={EVENT_COL: 'Event_Type', TIME_COL: 'Timestamp_Seconds'})
    beep_df = beep_df[['Beep_Number', 'Beep_Label', 'Event_Type', 'Timestamp_Seconds',
                       'Spacing_from_Previous']].reset_index(drop=True)

    print("\nALIGNMENT BEEPS IDENTIFIED:")
    for _, row in beep_df.iterrows():
        print(f"{row['Beep_Label']}: {row['Timestamp_Seconds']:.6f}s")
    print(f"Spacing mean {np.mean(spacings) * 1000:.3f}ms "
          f"(variation {(np.max(spacings) - np.min(spacings)) * 1000:.3f}ms)")

    base_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    output_file = os.path.join(output_dir or os.getcwd(), f"{base_name}_alignment_beeps.xlsx")
    beep_df.to_excel(output_file, index=False, engine='openpyxl')
    print(f"Alignment beeps saved to: {output_file}")
    return beep_df


def main():
    if len(sys.argv) < 2:
        print("Usage: python evt32_detector.py <data_folder> [csv_filename]")
        print("\nExamples:")
        print('  python evt32_detector.py "/path/to/data/folder"')
        print('  python evt32_detector.py "/path/to/data/folder" "events.csv"')
        print('  python evt32_detector.py "/path/to/events.csv"')
        print("\nThe script will:")
        print("  1. Find EVT32 events in the CSV")
        print("  2. Identify 5 beeps spaced ~254ms apart")
        print("  3. Save Excel file to CURRENT directory")
        sys.exit(1)
    
    arg1 = sys.argv[1]
    
    # Check if arg1 is a file or folder
    if os.path.isfile(arg1):
        # Direct path to CSV file
        csv_file = arg1
    elif os.path.isdir(arg1):
        # Folder path provided
        data_folder = arg1
        
        # Check if CSV filename provided as second argument
        if len(sys.argv) > 2:
            csv_filename = sys.argv[2]
            csv_file = os.path.join(data_folder, csv_filename)
        else:
            # Find CSV files in folder
            csv_files = sorted(f for f in os.listdir(data_folder) if f.endswith('.csv'))
            
            if len(csv_files) == 0:
                print(f"ERROR: No CSV files found in {data_folder}")
                sys.exit(1)
            
            if len(csv_files) == 1:
                csv_file = os.path.join(data_folder, csv_files[0])
                print(f"Found CSV file: {csv_files[0]}\n")
            else:
                print(f"Found {len(csv_files)} CSV files:")
                for i, f in enumerate(csv_files, 1):
                    print(f"  {i}. {f}")
                csv_file = os.path.join(data_folder, csv_files[0])
                print(f"\nUsing first file: {csv_files[0]}\n")
    else:
        print(f"ERROR: Not a valid file or folder: {arg1}")
        sys.exit(1)
    
    if not os.path.exists(csv_file):
        print(f"ERROR: File not found: {csv_file}")
        sys.exit(1)
    
    try:
        result = find_alignment_beeps_in_csv(csv_file, output_dir=None)
        
        if result is None:
            sys.exit(1)
        
        print("\n✓ Success! The 5 alignment beeps have been identified and exported.")
        print(f"✓ Output saved to current directory: {os.getcwd()}")
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()