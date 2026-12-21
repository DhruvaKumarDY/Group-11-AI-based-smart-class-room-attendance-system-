# AI-Based Smart Classroom Attendance System

## Project Overview
An AI-powered classroom attendance management system using face detection and face recognition.

## Technologies Used
- Python
- Flask
- OpenCV
- YuNet Face Detection
- SFace Face Recognition
- SQLite
- HTML, CSS and JavaScript

## Features
- Automatic face detection and recognition
- Student attendance recording
- Teacher dashboard
- Manual attendance management
- Timetable-based attendance scheduling
- Attendance database management

## Project Structure
- src/ - Main application source code
- models/ - YuNet and SFace models
- database/ - Local database folder
- dataset/ - Local student face dataset (not included in GitHub)

## Installation

1. Clone this repository.
2. Create a virtual environment:

   python3 -m venv venv

3. Activate it:

   source venv/bin/activate

4. Install dependencies:

   pip install -r requirements.txt

5. Run the application:

   python src/teacher_dashboard.py

6. Open:

   http://127.0.0.1:5000/dashboard

## Privacy
Student photographs, facial data and attendance databases are excluded from this repository.
