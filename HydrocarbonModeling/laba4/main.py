from dolfin import *

#DEFINE functions
C = Constant; DBC = DirichletBC; Func=Function; UE=UserExpression; E=Expression; inr=inner
set_log_level(LogLevel.ERROR)

mesh = Mesh('mesh.xml'); domains = MeshFunction('size_t', mesh, 'mesh_physical_region.xml')
mbcs = MeshFunction('size_t', mesh, 'mesh_facet_region.xml')
order=1; BDM = FiniteElement("BDM", triangle, order); DG = FiniteElement("DG", triangle, order-1)
mixed = MixedElement(BDM, DG, DG)
W=FunctionSpace(mesh, mixed)

dx=Measure('dx')(subdomain_data=domains); ds=Measure('ds')(subdomain_data=mbcs)
dw=TrialFunction(W); wt=TestFunction(W)
v,q,r=split(wt); w=Func(W); w0=Func(W)
u,p,s=split(w); u0,p0,s0=split(w0)
sm = 0.5*(s0+s)

class PressureBC(UE):
    def eval_cell(self, values, x, cell):
        values[0] = 1.0 - x[0]
class SaturationBC(UE):
    def eval(self, values, x): 
        values[0] = 1.0 if x[0] < DOLFIN_EPS else 0.0
        
pbar=PressureBC(); sbar=SaturationBC(); dt=C(0.001)
formula = " 1/max(exp(-pow(10*(x[1]-0.5-0.1*sin(10*x[0])), 2)), 0.01)"
kinv=E(formula, degree=2); zero=C(0.); Kinv=as_matrix(((kinv, zero), (zero, kinv)))
mu_rel=0.2
def linv(s):
    return  1.0/((1.0/mu_rel)*s**2 + (1. - s)**2)
def F(s):
    return s**2/(s**2+mu_rel*(1.-s)**2)
n=FacetNormal(mesh)
un=.5*(inr(u0,n)+sqrt(inr(u0,n)*inr(u0,n)))
un_h=.5*(inr(u0,n)-sqrt(inr(u0,n)*inr(u0,n)))
stab=inr(jump(r),un('+')*F(sm)('+')-un('-')*F(sm)('-'))*dS+r*un_h*sbar*ds

F1=inr(v, linv(sm)*Kinv*u)*dx-div(v)*p*dx+inr(v,pbar*n)*ds
F2=q*div(u)*dx
F3=r*(s-s0)*dx-dt*inr(grad(r),F(sm)*u)*dx+dt*r*F(sm)*un*ds+dt*stab
F=F1+F2+F3
J=derivative(F,w,dw)

problem=NonlinearVariationalProblem(F,w,J=J)
solver=NonlinearVariationalSolver(problem)

solver.parameters["newton_solver"]["linear_solver"] = "bicgstab"
solver.parameters["newton_solver"]["preconditioner"] = "default"
solver.parameters["newton_solver"]["absolute_tolerance"] = 1e-6
solver.parameters["newton_solver"]["relative_tolerance"] = 1e-5
solver.parameters["newton_solver"]["maximum_iterations"] = 10

folder="res/two_phase/"
u_f=File(folder+"velocity.pvd")
p_f=File(folder+"pressure.pvd")
s_f=File(folder+"saturation.pvd")

max_time_iters=100
for iter in range (max_time_iters +1) :
    print("Time iteration = %d" % iter )
    w0.assign(w)
    solver.solve()
    u, p, s = w.split()
    u_f << u
    p_f << p
    s_f << s
