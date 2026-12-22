-- Talentenza app (Claude test mode). Built into Talentenza.app by scripts/build_app.sh.
-- Double-click: checks the setup (an alert explains any problem), then opens a Terminal window running
-- scripts/Talentenza.command (no Enter key). Closing that window, closing the browser tab or pressing
-- "Stop Talentenza" stops everything. Double-clicking while it runs just opens the page.
on run
	-- The project folder is the one holding the real app (a Desktop shortcut is followed to it).
	set appPath to POSIX path of (path to me)
	set projectDir to do shell script "/usr/bin/dirname \"$(/bin/realpath " & quoted form of appPath & ")\""
	set launcher to projectDir & "/scripts/launcher.sh"
	try
		set status to do shell script "/bin/bash " & quoted form of launcher & " --check"
	on error errMsg
		display alert "Talentenza could not start" message errMsg as critical
		return
	end try
	if status is "running" then
		do shell script "/usr/bin/open http://localhost:8501"
		return
	end if
	do shell script "/usr/bin/open -a Terminal " & quoted form of (projectDir & "/scripts/Talentenza.command")
end run
