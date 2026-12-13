// The simulator owns free flight and normal response. Only the tangential
// velocity is modified by the game after an impulse-confirmed impact.
#include <box2d/box2d.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr float dt = 1.f/120;
constexpr int capacity = 32;

struct Table {
    b2WorldId w;
    b2ShapeDef shape = b2DefaultShapeDef();
    Table() {
        auto def = b2DefaultWorldDef();
        def.enableSleep = false;
        def.gravity = {0,0};
        def.restitutionThreshold = 0;
        def.hitEventThreshold = .01f;
        w = b2CreateWorld(&def);
        shape.material.friction = 0;
        shape.material.restitution = 1;
        shape.enableHitEvents = true;
    }
    ~Table() { b2DestroyWorld(w); }
    void wall(float y, b2Rot rotation) {
        auto def = b2DefaultBodyDef();
        def.position = {0,y};
        def.rotation = rotation;
        auto body = b2CreateBody(w,&def);
        auto box = b2MakeBox(10,.1f);
        b2CreatePolygonShape(body,&shape,&box);
    }
    b2BodyId puck(b2Vec2 pos, b2Vec2 vel) {
        auto def = b2DefaultBodyDef();
        def.type = b2_dynamicBody;
        def.enableSleep = false;
        def.motionLocks.angularZ = true;
        def.position = pos;
        def.linearVelocity = vel;
        auto body = b2CreateBody(w,&def);
        b2Circle circle{};
        circle.radius = .1f;
        b2CreateCircleShape(body,&shape,&circle);
        return body;
    }
    // Return elapsed full steps to the next recorded hit, or a negative error.
    int hit(b2BodyId body, b2Vec2 &before, b2Vec2 &after) {
        for(int step=1; step<=120; ++step) {
            before = b2Body_GetLinearVelocity(body);
            b2World_Step(w,dt,2);
            const auto events = b2World_GetContactEvents(w);
            if(events.hitCount == 0) continue;
            if(events.hitCount != 1) return -2;
            after = b2Body_GetLinearVelocity(body);
            if(!std::isfinite(after.x) || !std::isfinite(after.y)) return -3;
            return step;
        }
        return -1;
    }
};
}

// k=0 is a pure damper. k>0 is an orthogonal scatter plus a circular delay line.
// Positive status is a one-based failed trial. diag holds maxima before any edit.
extern "C" int hs_trace(int count, int T, const float *initial, const float *c,
        const int32_t *k, float *obs, int32_t *steps, float *diag) {
    std::fill_n(diag,3,0.f);
    for(int r=0; r<count; ++r) {
        if(k[r]<0 || k[r]>capacity || !(std::abs(c[r])<=1)) return -4;
        Table table;
        table.wall(.35f,{1,0});
        table.wall(-.35f,{1,0});
        const auto p = table.puck({0,0},{initial[r],3});
        float s[capacity]{};
        const float q = std::sqrt(1.f-c[r]*c[r]);
        obs[r*(T+1)] = initial[r];
        int now = 0;
        for(int i=0; i<T; ++i) {
            b2Vec2 v{},out{};
            const int elapsed = table.hit(p,v,out);
            if(elapsed<0 || v.y*out.y>=0) return r+1;
            now += elapsed;
            steps[r*T+i] = now;
            diag[0] = std::max(diag[0],std::abs(v.y+out.y));
            diag[1] = std::max(diag[1],std::abs(v.x-out.x));
            float u = c[r]*v.x;
            if(k[r]>0) {
                float &slot = s[i%k[r]];
                u += q*slot;
                slot = q*v.x-c[r]*slot;
                double energy = double(u)*u;
                for(int j=0;j<k[r];++j) energy+=double(s[j])*s[j];
                diag[2] = std::max(diag[2],float(std::abs(energy-double(initial[r])*initial[r])));
            }
            b2Body_SetLinearVelocity(p,{u,out.y});
            obs[r*(T+1)+i+1] = b2Body_GetLinearVelocity(p).x;
        }
    }
    return 0;
}

// One fresh table per shot. Input and output are world velocities [N,3,M,2].
// lambda adds a shear to rail C. At lambda=0 all impacts are unedited.
extern "C" int hs_rails(int N, int M, const float *in, const float *lambda,
        float *after, int32_t *steps, float *diag) {
    constexpr b2Vec2 directions[3] = {{1,0},{.7071067812f,.7071067812f},{.894427191f,.4472135955f}};
    std::fill_n(diag,2,0.f);
    for(int r=0;r<N;++r) for(int j=0;j<3;++j) for(int shot=0;shot<M;++shot) {
        const int i = (3*r+j)*M+shot;
        const auto rot = b2MakeRotFromUnitVector(directions[j]);
        const b2Vec2 normal{-rot.s,rot.c}, tangent{rot.c,rot.s};
        Table table;
        table.wall(0,rot);
        const auto body = table.puck(b2MulSV(.35f,normal),{in[2*i],in[2*i+1]});
        b2Vec2 v{},out{};
        steps[i] = table.hit(body,v,out);
        const float vn = b2Dot(normal,v);
        if(steps[i]<0 || vn>=0 || b2Dot(normal,out)<=0) return i+1;
        diag[0] = std::max(diag[0],std::abs(vn+b2Dot(normal,out)));
        diag[1] = std::max(diag[1],std::abs(b2Dot(tangent,b2Sub(v,out))));
        if(j==2 && lambda[r]!=0)
            b2Body_SetLinearVelocity(body,b2MulAdd(out,2.5f*lambda[r]*vn,tangent));
        const b2Vec2 result = b2Body_GetLinearVelocity(body);
        after[2*i] = result.x;
        after[2*i+1] = result.y;
    }
    return 0;
}


// Examiner-only laws. Each row of params is [launch, c, w[3], rho[3]].
// size is a lag or a number of oscillator pairs. The final diagnostic tracks
// u^2 + stored squared amplitude + dissipated squared amplitude against u0^2.
extern "C" int hs_blind(int n, int family, const int32_t *size, const float *params,
                        float *obs, float *diag) {
    enum { damper, delay, decay, long_delay, coupled, nonlinear };
    constexpr int T = 24;
    if(n<1 || n>100000 || family<damper || family>nonlinear ||
       !size || !params || !obs || !diag) return -1;
    std::fill_n(diag,3,0.f);
    for(int r=0; r<n; ++r) {
        const int m = size[r];
        const float *a = params+8*r;
        const float *w = a+2, *rho = a+5;
        const double c = a[1], launch = a[0];
        if(!(std::abs(launch)>=.6f && std::abs(launch)<=1.6f && c>0 && c<1) ||
           (family==damper && m!=0) ||
           ((family==delay || family==decay) && (m<1 || m>4)) ||
           (family==long_delay && (m<5 || m>8)) ||
           (family==coupled && (m<2 || m>3)) ||
           (family==nonlinear && m!=1)) return -2;
        for(int j=0;j<3;++j)
            if(!std::isfinite(w[j]) || !(rho[j]>0 && rho[j]<=1)) return -3;

        Table table;
        table.wall(.35f,{1,0});
        table.wall(-.35f,{1,0});
        const auto p = table.puck({0,0},{a[0],3});
        float *trace = obs+r*(T+1);
        trace[0] = a[0];
        double x[8]{}, y[3]{}, loss = 0;
        const double q = std::sqrt(1-c*c);
        for(int i=0;i<T;++i) {
            b2Vec2 v{}, out{};
            if(table.hit(p,v,out)<0 || v.y*out.y>=0) return r+1;
            diag[0] = std::max(diag[0],std::abs(v.y+out.y));
            diag[1] = std::max(diag[1],std::abs(v.x-out.x));
            const double u = v.x;
            double next = c*u;
            if(family==damper) {
                loss += (1-c*c)*u*u;
            } else if(family==coupled) {
                // Scatter against the normalized sum of the in-phase coordinates.
                const double inv = 1/std::sqrt(double(m));
                double h = 0;
                for(int j=0;j<m;++j) h += inv*x[j];
                next += q*h;
                const double shift = (q*u-(1+c)*h)*inv;
                for(int j=0;j<m;++j) {
                    const double b = x[j]+shift, d = y[j], f = rho[j];
                    const double co = std::cos(double(w[j])), si = std::sin(double(w[j]));
                    loss += (1-f*f)*(b*b+d*d);
                    x[j] = f*(co*b-si*d);
                    y[j] = f*(si*b+co*d);
                }
            } else if(family==nonlinear) {
                // The occupied hidden coordinate changes the phase, not the norm.
                const double s = x[0];
                const double theta = std::acos(c)+w[0]*s*s/(.5+s*s);
                const double co = std::cos(theta), si = std::sin(theta);
                next = co*u+si*s;
                x[0] = co*s-si*u;
            } else {
                // Energy leaves a leaky delay line once per write, not every tick.
                double &slot = x[i%m];
                const double stored = q*u-c*slot;
                next += q*slot;
                const double f = family==decay ? rho[0] : 1.;
                slot = f*stored;
                loss += (1-f*f)*stored*stored;
            }
            b2Body_SetLinearVelocity(p,{float(next),out.y});
            trace[i+1] = b2Body_GetLinearVelocity(p).x;
            double total = loss+double(trace[i+1])*trace[i+1];
            for(double z : x) total += z*z;
            for(double z : y) total += z*z;
            if(!std::isfinite(total)) return r+1;
            diag[2] = std::max(diag[2],float(std::abs(total-launch*launch)));
        }
    }
    return 0;
}
