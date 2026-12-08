l = 1;
ls = 0.01;

Point(1) = {0, 0, 0, ls};
Point(2) = {0, l, 0, ls};
Point(3) = {l, l, 0, ls};
Point(4) = {l, 0, 0, ls};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};

Line Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Physical Line(1) = {1};
Physical Line(2) = {2};
Physical Line(3) = {3};
Physical Line(4) = {4};
Physical Surface(1) = {1};
