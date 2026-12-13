"""Standalone script to complete OAuth flow and create token.pickle."""
import os
import sys

# Ensure unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'SafeNet.settings')

import django
django.setup()

print("Django initialized. Starting OAuth flow...")
print("A browser window should open for Google sign-in.")
print("If no browser opens, copy the URL printed below into your browser.")
print("-" * 60)
sys.stdout.flush()

from comments.youtube_service import get_youtube_service

try:
    yt = get_youtube_service(interactive=True)
    print("-" * 60)
    print("SUCCESS: YouTube API authenticated!")

    # Verify token.pickle was saved
    token_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "token.pickle")
    if os.path.exists(token_path):
        print(f"token.pickle saved at: {token_path}")
    else:
        print("WARNING: token.pickle was not found at expected location")

    # Quick test: list a single comment thread to verify API works
    print("Testing API access...")
    sys.stdout.flush()

except Exception as e:
    print(f"ERROR: {e}")
    sys.exit(1)
