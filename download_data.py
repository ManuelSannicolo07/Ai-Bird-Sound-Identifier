import kagglehub
kagglehub.login()

# Download latest version
path = kagglehub.competition_download('birdclef-2025')


print("Path to competition files:", path)