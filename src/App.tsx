import { useEffect } from 'react';
import { Announcement } from './components/Announcement';
import { Header } from './components/Header';
import { Footer } from './components/Footer';
import { CartDrawer } from './components/CartDrawer';
import { useRouter } from './lib/router';
import { syncCustomProductsFromServer } from './lib/customProducts';
import { Home } from './pages/Home';
import { Shop } from './pages/Shop';
import { Product } from './pages/Product';
import { Wishlist } from './pages/Wishlist';
import { Checkout } from './pages/Checkout';
import { CustomerOrders } from './pages/Orders';
import { SignIn } from './pages/SignIn';
import { TryVirtually } from './pages/TryVirtually';
import { AdminLayout } from './admin/AdminLayout';
import { AdminOverview } from './admin/AdminOverview';
import { AdminForecast } from './admin/AdminForecast';
import { AdminAnalytics } from './admin/AdminAnalytics';
import { AdminInventory } from './admin/AdminInventory';
import { AdminProducts } from './admin/AdminProducts';
import { AdminOrders } from './admin/AdminOrders';
import { AdminRules } from './admin/AdminRules';
import { AdminModels } from './admin/AdminModels';
import { AdminLogin } from './admin/AdminLogin';
import { useAdminAuth } from './admin/auth';

/* ------------------------------ Admin app ------------------------------ */

function AdminApp() {
  const { path } = useRouter();
  const { isAuthed } = useAdminAuth();
  if (!isAuthed) return <AdminLogin />;

  let page = <AdminOverview />;
  if (path === '/admin/forecast') page = <AdminForecast />;
  else if (path === '/admin/inventory') page = <AdminInventory />;
  else if (path === '/admin/products') page = <AdminProducts />;
  else if (path === '/admin/orders') page = <AdminOrders />;
  else if (path === '/admin/analytics') page = <AdminAnalytics />;
  else if (path === '/admin/rules') page = <AdminRules />;
  else if (path === '/admin/models') page = <AdminModels />;
  return <AdminLayout>{page}</AdminLayout>;
}

/* ---------------------------- Storefront app --------------------------- */

function StoreRoutes() {
  const { path } = useRouter();
  if (path.startsWith('/product/')) return <Product />;
  if (path.startsWith('/shop')) return <Shop />;
  if (path === '/wishlist') return <Wishlist />;
  if (path === '/checkout') return <Checkout />;
  if (path === '/orders') return <CustomerOrders />;
  if (path === '/signin') return <SignIn />;
  if (path === '/try-virtually') return <TryVirtually />;
  return <Home />;
}

function StoreApp() {
  return (
    <div className="flex min-h-screen flex-col bg-white text-[#1a1714]">
      <Announcement />
      <Header />
      <main className="flex-1">
        <StoreRoutes />
      </main>
      <Footer />
      <CartDrawer />
    </div>
  );
}

/* -------------------------------- Root --------------------------------- */

export default function App() {
  const { path, navigate } = useRouter();

  // Back-compat: the forecasting view now lives in the admin console.
  useEffect(() => {
    if (path === '/dashboard') navigate('/admin');
  }, [path, navigate]);

  // Pull admin-added products from the server into the local mirror on load.
  useEffect(() => {
    void syncCustomProductsFromServer();
  }, []);

  if (path === '/admin' || path.startsWith('/admin/')) return <AdminApp />;
  return <StoreApp />;
}
