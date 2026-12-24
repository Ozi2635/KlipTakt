Option Explicit

Dim fso, shell, appDir, pythonwPath, scriptPath

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwPath = fso.BuildPath(appDir, ".venv\Scripts\pythonw.exe")
scriptPath = fso.BuildPath(appDir, "ui\app.py")

If Not fso.FileExists(pythonwPath) Then
    MsgBox "Virtual environment (.venv) not found." & vbCrLf & _
           "Please run kurulum.bat first to complete setup.", _
           vbExclamation, "KlipTakt"
    WScript.Quit 1
End If

shell.CurrentDirectory = appDir
shell.Run """" & pythonwPath & """ """ & scriptPath & """", 0, False
