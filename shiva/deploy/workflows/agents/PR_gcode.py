
PR_code = ''' 
%
( PR 56 - Profile Cut )
G21         ( Set units to mm )
G17         ( XY plane selection )
G90         ( Absolute positioning )

T1 M06      ( Tool change - diamond tip )
M08         ( Coolant ON )
S5000 M03   ( Spindle ON clockwise at 5000 RPM )

G00 X0 Y0   ( Rapid move to start position )
G00 Z5      ( Safe height above part )

( First cut at 1mm depth )
G01 Z-1.0 F200

( Cut the outer profile - rectangle 100mm x 50mm )
G01 X100 Y0 F200
G01 X100 Y50
G01 X0   Y50
G01 X0   Y0

G00 Z5      ( Retract to safe height )
M09         ( Coolant OFF )
M05         ( Spindle OFF )
G00 X0 Y0   ( Home )

M30         ( End of program )
%

'''