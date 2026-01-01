import joblib

def collect_stagei_pkl(root_dir) -> dict:
    """Collect all stagei.pkl files from the given root directory.

    Args:
        root_dir (str): The root directory to search for stagei.pkl files.

    Returns:
        dict: A dictionary mapping file paths to their loaded contents.
    """
    import os
    collected_data = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('stagei.pkl'):
                subject_name = os.path.basename(dirpath)
                collected_data[subject_name] = os.path.join(dirpath, filename)
    return collected_data

def main():
    import shutil, os
    root_directory = './output'  # Replace with the actual root directory
    target_directory = './collected_stagei'  # Replace with the actual target directory
    os.makedirs(target_directory, exist_ok=True)
    collected_files = collect_stagei_pkl(root_directory)
    for subject, file_path in collected_files.items():
        shutil.copy(file_path, os.path.join(target_directory, f"{subject}_stagei.pkl"))
        print(f"Copied {file_path} to {target_directory} as {subject}_stagei.pkl")

if __name__ == '__main__':
    main()