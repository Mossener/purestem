Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.Environment("Process")("PYTHONPATH") = baseDir & "\src"
WshShell.Run """C:\Users\SZKES\AppData\Local\Programs\Python\Python311\pythonw.exe"" -m purestem app", 0, False
