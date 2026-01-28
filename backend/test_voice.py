#!/usr/bin/env python3
"""
Test script for voice recognition system
Helps verify that voice enrollment and identification work correctly
"""

import requests
import os
import sys

BACKEND_URL = "http://127.0.0.1:5001"

def test_server_status():
    """Test if server is running"""
    print("🔍 Testing server connection...")
    try:
        response = requests.get(BACKEND_URL)
        data = response.json()
        print(f"✅ Server is running!")
        print(f"   Status: {data.get('status')}")
        print(f"   Enrolled voices: {data.get('enrolled_voices', 0)}")
        print(f"   Voice names: {data.get('enrolled_names', [])}")
        return True
    except Exception as e:
        print(f"❌ Server not accessible: {e}")
        print("   Make sure server.py is running on port 5001")
        return False

def list_enrolled_voices():
    """List all enrolled voices"""
    print("\n📋 Listing enrolled voices...")
    try:
        response = requests.get(f"{BACKEND_URL}/voices")
        data = response.json()
        count = data.get('enrolled_count', 0)
        names = data.get('enrolled_names', [])
        
        print(f"✅ Total enrolled: {count}")
        if names:
            for i, name in enumerate(names, 1):
                print(f"   {i}. {name}")
        else:
            print("   No voices enrolled yet")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def enroll_voice(audio_file, name):
    """Enroll a voice"""
    print(f"\n🎙️  Enrolling voice for: {name}")
    
    if not os.path.exists(audio_file):
        print(f"❌ Audio file not found: {audio_file}")
        return False
    
    try:
        with open(audio_file, 'rb') as f:
            files = {'file': f}
            data = {'name': name}
            response = requests.post(f"{BACKEND_URL}/enroll", files=files, data=data)
            result = response.json()
            
            if result.get('status') == 'success':
                print(f"✅ Voice enrolled successfully!")
                print(f"   Message: {result.get('message')}")
                print(f"   Total enrolled: {result.get('enrolled_count')}")
                return True
            else:
                print(f"❌ Enrollment failed: {result.get('error')}")
                return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def identify_voice(audio_file):
    """Identify a voice"""
    print(f"\n🔍 Identifying voice from: {audio_file}")
    
    if not os.path.exists(audio_file):
        print(f"❌ Audio file not found: {audio_file}")
        return False
    
    try:
        with open(audio_file, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{BACKEND_URL}/identify", files=files)
            result = response.json()
            
            if result.get('status') == 'success':
                print(f"✅ Voice identified!")
                print(f"   Identified as: {result.get('identified_as')}")
                print(f"   Confidence: {result.get('confidence') * 100:.1f}%")
                
                if result.get('all_scores'):
                    print(f"\n   All similarity scores:")
                    for name, score in sorted(result['all_scores'].items(), key=lambda x: x[1], reverse=True):
                        print(f"      {name}: {score * 100:.1f}%")
                return True
            else:
                print(f"⚠️  Voice not recognized")
                print(f"   Best match: {result.get('best_match')}")
                print(f"   Confidence: {result.get('confidence') * 100:.1f}%")
                print(f"   (Below threshold of {result.get('threshold') * 100:.0f}%)")
                return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def delete_voice(name):
    """Delete an enrolled voice"""
    print(f"\n🗑️  Deleting voice: {name}")
    try:
        response = requests.delete(f"{BACKEND_URL}/voices/{name}")
        result = response.json()
        
        if result.get('status') == 'success':
            print(f"✅ Voice deleted: {name}")
            print(f"   Remaining voices: {result.get('enrolled_count')}")
            return True
        else:
            print(f"❌ Deletion failed: {result.get('error')}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def clear_all_voices():
    """Clear all enrolled voices"""
    print("\n🗑️  Clearing all voices...")
    try:
        response = requests.post(f"{BACKEND_URL}/voices/clear")
        result = response.json()
        
        if result.get('status') == 'success':
            print("✅ All voices cleared!")
            return True
        else:
            print(f"❌ Clear failed: {result.get('error')}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def interactive_menu():
    """Interactive menu for testing"""
    while True:
        print("\n" + "="*50)
        print("🎙️  VOICE RECOGNITION TEST MENU")
        print("="*50)
        print("1. Check server status")
        print("2. List enrolled voices")
        print("3. Enroll a voice")
        print("4. Identify a voice")
        print("5. Delete a voice")
        print("6. Clear all voices")
        print("0. Exit")
        print("="*50)
        
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == '0':
            print("\n👋 Goodbye!")
            break
        elif choice == '1':
            test_server_status()
        elif choice == '2':
            list_enrolled_voices()
        elif choice == '3':
            audio_file = input("Enter audio file path: ").strip()
            name = input("Enter person's name: ").strip()
            if audio_file and name:
                enroll_voice(audio_file, name)
        elif choice == '4':
            audio_file = input("Enter audio file path: ").strip()
            if audio_file:
                identify_voice(audio_file)
        elif choice == '5':
            name = input("Enter name to delete: ").strip()
            if name:
                delete_voice(name)
        elif choice == '6':
            confirm = input("Delete ALL voices? (yes/no): ").strip().lower()
            if confirm == 'yes':
                clear_all_voices()
        else:
            print("❌ Invalid choice!")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    print("🎙️  Voice Recognition System - Test Script")
    print("="*50)
    
    # First check if server is running
    if not test_server_status():
        print("\n⚠️  Please start the backend server first:")
        print("   cd backend")
        print("   python server.py")
        sys.exit(1)
    
    # Start interactive menu
    interactive_menu()