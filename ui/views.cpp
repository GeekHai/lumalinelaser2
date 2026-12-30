#include "views.hpp"
#include <QFile>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QResizeEvent>
#include <QSvgRenderer>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

namespace luma {
QIcon icon(QString name, QString color, int size) {
    QFile file(":/icons/" + name + ".svg");
    file.open(QIODevice::ReadOnly);
    QSvgRenderer renderer(file.readAll().replace("currentColor", color.toUtf8()));
    QPixmap pix(size * 2, size * 2);
    pix.fill(Qt::transparent);
    QPainter painter(&pix);
    renderer.render(&painter);
    painter.end();
    pix.setDevicePixelRatio(2);
    return QIcon(pix);
}

void CameraView::setFrame(const StereoFrame &f, bool right) {
    if (sequence == f.sequence && !image.isNull()) return;
    sequence = f.sequence;
    const auto &pixels = right ? f.right : f.left;
    if (pixels.empty()) image = {};
    else {
        QImage gray(pixels.data(), f.width, f.height, f.width, QImage::Format_Grayscale8);
        image = gray.copy();
    }
    update();
}

void CameraView::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.fillRect(rect(), QColor("#10191d"));
    if (image.isNull()) return;
    if (paintedSequence != sequence) {
        paintedSequence = sequence;
        ++paintCount;
    }
    QRect dest(QPoint(), image.size().scaled(size(), Qt::KeepAspectRatio));
    dest.moveCenter(rect().center());
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    painter.drawImage(dest, image);
}

struct CloudView::RenderWorker {
    struct Job {
        std::shared_ptr<const Cloud> cloud;
        QSize size;
        QQuaternion rotation;
        QVector3D center;
        QPointF pan;
        double radius = 1.0;
        double scale = 1.0;
        std::uint64_t serial = 0;
    };

    CloudView *owner = nullptr;
    std::mutex mutex;
    std::condition_variable cv;
    bool stopping = false;
    bool hasPending = false;
    Job pending;
    std::thread thread;

    explicit RenderWorker(CloudView *view) : owner(view) {
        thread = std::thread([this] { run(); });
    }

    ~RenderWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            hasPending = false;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }

    void submit(Job job) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending = std::move(job);
            hasPending = true;
        }
        cv.notify_one();
    }

    static QImage renderJob(const Job &job) {
        QImage img(job.size, QImage::Format_RGB32);
        img.fill(QColor("#142126"));
        const int w = job.size.width();
        const int h = job.size.height();
        if (w <= 1 || h <= 1) return img;

        QPainter bg(&img);
        bg.setPen(QColor("#203238"));
        const int cx = w / 2;
        const int cy = h / 2;
        for (int i = -w; i <= w; i += 64) {
            bg.drawLine(cx + i - h, 0, cx + i + h, h);
            bg.drawLine(cx + i + h, 0, cx + i - h, h);
        }
        bg.end();

        if (!job.cloud || job.cloud->empty()) return img;

        const auto rot = job.rotation.toRotationMatrix();
        const double invTwoR = 1.0 / std::max(1e-6, 2.0 * job.radius);
        const auto &pts = *job.cloud;
        const std::size_t stride = std::max<std::size_t>(1, pts.size() / 200000);
        const double ox = w * 0.5 + job.pan.x();
        const double oy = h * 0.5 + job.pan.y();

        for (std::size_t i = 0; i < pts.size(); i += stride) {
            const auto &pt = pts[i];
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            const double dx = pt.x - job.center.x();
            const double dy = pt.y - job.center.y();
            const double dz = pt.z - job.center.z();
            const double rx = rot(0, 0) * dx + rot(0, 1) * dy + rot(0, 2) * dz;
            const double ry = rot(1, 0) * dx + rot(1, 1) * dy + rot(1, 2) * dz;
            const double rz = rot(2, 0) * dx + rot(2, 1) * dy + rot(2, 2) * dz;
            const int px = static_cast<int>(ox + rx * job.scale);
            const int py = static_cast<int>(oy - ry * job.scale);
            if (px >= 0 && px < w && py >= 0 && py < h) {
                const double depth = std::clamp(rz * invTwoR + 0.5, 0.0, 1.0);
                const int r = static_cast<int>(60.0 + depth * 195.0);
                const int g = static_cast<int>(185.0 + depth * 45.0);
                const int b = static_cast<int>(255.0 - depth * 155.0);
                const QRgb color = qRgb(r, g, b);
                img.setPixel(px, py, color);
                if (px + 1 < w) img.setPixel(px + 1, py, color);
                if (py + 1 < h) img.setPixel(px, py + 1, color);
            }
        }
        return img;
    }

    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stopping || hasPending; });
                if (stopping) return;
                job = std::move(pending);
                hasPending = false;
            }
            QImage frame = renderJob(job);
            QMetaObject::invokeMethod(owner, [view = owner, image = std::move(frame)]() mutable {
                view->rendered_ = std::move(image);
                view->update();
            }, Qt::QueuedConnection);
        }
    }
};

CloudView::CloudView(QWidget *parent)
    : QWidget(parent), worker_(std::make_unique<RenderWorker>(this)) {
    setFocusPolicy(Qt::StrongFocus);
    setCursor(Qt::OpenHandCursor);
}

CloudView::~CloudView() {
    // 析构前先停止后台渲染线程，避免回调悬空 this 指针。
    worker_.reset();
}

void CloudView::setCloud(Cloud incoming, bool attached) {
    const bool hadPoints = cloud_ && !cloud_->empty();
    const bool hasNew = !incoming.empty();
    ready_ = attached;
    if (!hadPoints && !hasNew) {
        rendered_ = {};
        update();
        return;
    }
    cloud_ = std::make_shared<Cloud>(std::move(incoming));
    if (!hadPoints && hasNew) {
        resetView();
    } else {
        updateGeometry();
        scheduleRender();
    }
}

void CloudView::resetView() {
    updateGeometry();
    zoom_ = 1.0;
    rotation_ = {};
    pan_ = {};
    pivot_ = center_;
    rotating_ = false;
    panning_ = false;
    setCursor(Qt::OpenHandCursor);
    scheduleRender();
}

void CloudView::updateGeometry() {
    if (!cloud_ || cloud_->empty()) {
        center_ = {};
        radius_ = 1.0;
        return;
    }
    float minX = std::numeric_limits<float>::max(), maxX = std::numeric_limits<float>::lowest();
    float minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
    bool found = false;
    for (const auto &p : *cloud_) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        found = true;
        minX = std::min(minX, p.x); maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y); maxY = std::max(maxY, p.y);
        minZ = std::min(minZ, p.z); maxZ = std::max(maxZ, p.z);
    }
    if (!found) {
        center_ = {};
        radius_ = 1.0;
        return;
    }
    center_ = {(minX + maxX) * 0.5f, (minY + maxY) * 0.5f, (minZ + maxZ) * 0.5f};
    const double rx = maxX - minX, ry = maxY - minY, rz = maxZ - minZ;
    radius_ = std::max(1e-6, 0.5 * std::sqrt(rx * rx + ry * ry + rz * rz));
}

double CloudView::viewScale() const {
    return zoom_ * 0.85 * std::min(std::max(1, width()), std::max(1, height())) / (2.0 * radius_);
}

QVector3D CloudView::pivotAt(const QPoint &pos) const {
    if (!cloud_ || cloud_->empty()) return center_;
    const double scale = viewScale();
    const std::size_t stride = std::max<std::size_t>(1, cloud_->size() / 100000);
    double bestDistSq = 20.0 * 20.0;
    bool found = false;
    QVector3D best;
    for (std::size_t i = 0; i < cloud_->size(); i += stride) {
        const auto &pt = (*cloud_)[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        const QVector3D rel(pt.x - center_.x(), pt.y - center_.y(), pt.z - center_.z());
        const QVector3D view = rotation_.rotatedVector(rel);
        const double x = width() * 0.5 + pan_.x() + view.x() * scale;
        const double y = height() * 0.5 + pan_.y() - view.y() * scale;
        const double d2 = (x - pos.x()) * (x - pos.x()) + (y - pos.y()) * (y - pos.y());
        if (d2 < bestDistSq) {
            bestDistSq = d2;
            best = {pt.x, pt.y, pt.z};
            found = true;
        }
    }
    if (found) return best;
    const QVector3D viewPt(static_cast<float>((pos.x() - width() * 0.5 - pan_.x()) / scale),
                           static_cast<float>(-(pos.y() - height() * 0.5 - pan_.y()) / scale), 0.0f);
    return center_ + rotation_.conjugated().rotatedVector(viewPt);
}

void CloudView::scheduleRender() {
    if (!worker_ || width() <= 1 || height() <= 1) return;
    if (!cloud_ || cloud_->empty()) {
        rendered_ = {};
        update();
        return;
    }
    RenderWorker::Job job;
    job.cloud = cloud_;
    job.size = size();
    job.rotation = rotation_;
    job.center = center_;
    job.pan = pan_;
    job.radius = radius_;
    job.scale = viewScale();
    worker_->submit(std::move(job));
}

void CloudView::resizeEvent(QResizeEvent *event) {
    QWidget::resizeEvent(event);
    scheduleRender();
}

void CloudView::mousePressEvent(QMouseEvent *event) {
    if (!cloud_ || cloud_->empty()) return;
    if (event->button() == Qt::LeftButton) {
        rotating_ = true;
        lastMouse_ = event->pos();
        pivot_ = pivotAt(event->pos());
        setCursor(Qt::ClosedHandCursor);
    } else if (event->button() == Qt::RightButton || event->button() == Qt::MiddleButton) {
        panning_ = true;
        lastMouse_ = event->pos();
        setCursor(Qt::SizeAllCursor);
    }
}

void CloudView::mouseMoveEvent(QMouseEvent *event) {
    if (!rotating_ && !panning_) return;
    const QPoint delta = event->pos() - lastMouse_;
    lastMouse_ = event->pos();
    if (rotating_) {
        const QQuaternion horiz = QQuaternion::fromAxisAndAngle(0.f, 1.f, 0.f, float(delta.x() * 0.5));
        const QQuaternion vert = QQuaternion::fromAxisAndAngle(1.f, 0.f, 0.f, float(delta.y() * 0.5));
        const QQuaternion nextRot = (vert * horiz * rotation_).normalized();
        const QVector3D relPivot = pivot_ - center_;
        const QVector3D oldV = rotation_.rotatedVector(relPivot);
        const QVector3D newV = nextRot.rotatedVector(relPivot);
        const double s = viewScale();
        pan_.rx() += (oldV.x() - newV.x()) * s;
        pan_.ry() -= (oldV.y() - newV.y()) * s;
        rotation_ = nextRot;
    } else if (panning_) {
        pan_ += delta;
    }
    scheduleRender();
}

void CloudView::mouseReleaseEvent(QMouseEvent *) {
    rotating_ = false;
    panning_ = false;
    setCursor(Qt::OpenHandCursor);
}

void CloudView::mouseDoubleClickEvent(QMouseEvent *) {
    if (cloud_ && !cloud_->empty()) resetView();
}

void CloudView::wheelEvent(QWheelEvent *event) {
    if (!cloud_ || cloud_->empty()) return;
    const double factor = std::pow(1.15, event->angleDelta().y() / 120.0);
    const double nextZoom = std::clamp(zoom_ * factor, 0.1, 50.0);
    const double ratio = nextZoom / zoom_;
    const QPointF cursor = event->position();
    const QPointF mid(width() * 0.5, height() * 0.5);
    pan_ = cursor - mid - (cursor - mid - pan_) * ratio;
    zoom_ = nextZoom;
    scheduleRender();
}

void CloudView::paintEvent(QPaintEvent *) {
    QPainter p(this);
    if (!rendered_.isNull() && cloud_ && !cloud_->empty()) {
        p.drawImage(rect(), rendered_);
    } else {
        p.fillRect(rect(), QColor("#142126"));
        p.setRenderHint(QPainter::Antialiasing);
        p.translate(rect().center());
        p.setPen(QColor("#24363c"));
        for (int i = -width(); i <= width(); i += 56) {
            for (int direction : {-1, 1})
                p.drawLine(i - height() * direction, -height() / 2, i + height() * direction, height() / 2);
        }
        icon("box", "#87a1aa", 32).paint(&p, QRect(-16, -36, 32, 32));
        p.setPen(QColor("#c4d4d9"));
        p.drawText(QRect(-220, 4, 440, 26), Qt::AlignCenter,
                   ready_ ? "双目标定已就绪 · 启动电机扫描开始实时三维重建" : "请先完成或导入双目标定以启用三维重建");
        p.resetTransform();
    }

    // 绘制随当前视角旋转的左下角 XYZ 坐标轴指示器
    p.setRenderHint(QPainter::Antialiasing);
    p.translate(46, height() - 34);
    const auto drawAxis = [&](const QVector3D &vec, const QColor &color, const char *label) {
        const QVector3D r = rotation_.rotatedVector(vec);
        const QPointF end(r.x() * 26.0, -r.y() * 26.0);
        p.setPen(QPen(color, 2));
        p.drawLine(QPointF(), end);
        p.drawText(end * 1.35 + QPointF(-4, 4), label);
    };
    drawAxis({1, 0, 0}, QColor("#fd907c"), "X");
    drawAxis({0, 1, 0}, QColor("#6bc997"), "Y");
    drawAxis({0, 0, 1}, QColor("#73bbfa"), "Z");
}
}
